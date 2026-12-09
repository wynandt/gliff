//! One client session: output setup, the capture/encode/send loop, and input.

use std::future::Future;
use std::ops::{ControlFlow, Deref, DerefMut};
use std::os::fd::AsFd;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

use bytes::Bytes;
use gliff_proto::clipboard::CHUNK;
use gliff_proto::{
    features, version_mismatch, ChromaMode, ClientCaps, ClientMsg, ClipboardMsg, Codec, Greeting,
    OutputInfo as ProtoOutput, Rect, ServerMsg, SessionInfo, VideoPipeline, ERROR_ENDED_BY_HOST,
    ERROR_NO_CHROMA, ERROR_NO_CODEC, ERROR_SETUP, ERROR_VERSION, PROTOCOL_VERSION,
};
use gliff_sw::VideoMode;
use gliff_transport::clipboard::progress::Jobs;
use gliff_transport::clipboard::{outbound_channel, Side, Transfers};
use gliff_transport::Framed;
use gliff_vk::{DmabufPlane, EncodedFrame, Encoder, EncoderSettings, Gpu};

use crate::rate::{cpu_rebuild_due, Ladder, LinkEstimator, RateController};
use crate::writer::Writer;
use hypr_capture::{CaptureConfig, CaptureEvent, CaptureMode, CapturedFrame, Capturer, SizeLimit};
use hypr_input::{Axis as InAxis, Clipboard, ClipboardEvent, Input, InputCmd, InputConfig};
use hypr_wl::Target;

use crate::clipboard::Bridge;
use crate::notify;

pub struct Config {
    pub target: Target,
    pub output: Option<String>,
    pub render_node: PathBuf,
    pub low_bandwidth: bool,
    pub bitrate: Option<u32>,
    pub video: VideoMode,
    /// Dual-stream 4:4:4 on the CPU tier too (it defaults to Single420).
    pub full_chroma: bool,
    /// What the capture ring is made of; `Shm` implies the CPU tier.
    pub capture: CaptureMode,
    /// Session-wide frame-rate ceiling (5 to 240, default 60).
    pub max_fps: u32,
}

/// Events from the capture thread.
enum Incoming {
    Frame(CapturedFrame),
    Cursor {
        width: u32,
        height: u32,
        hot_x: i32,
        hot_y: i32,
        argb: Vec<u8>,
    },
    CursorPos {
        x: f64,
        y: f64,
        visible: bool,
    },
    Stopped,
    Error(String),
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Serve one client until it leaves or `shutdown` resolves. On shutdown the
/// client is told not to reconnect, and the session ends in order with `Ok`.
pub async fn run<R, W, S>(rd: R, wr: W, cfg: Config, shutdown: S) -> Result<()>
where
    R: AsyncRead + Unpin + 'static,
    W: AsyncWrite + Unpin + 'static,
    S: Future<Output = ()>,
{
    let mut shutdown = std::pin::pin!(shutdown);
    let mut reader = Framed::new(rd);
    let mut writer = Framed::new(wr);

    let (keymap, caps) = tokio::select! {
        hello = handshake(&mut reader, &mut writer) => hello?,
        () = &mut shutdown => {
            tracing::info!("session ended by signal");
            let _ = tokio::time::timeout(END_NOTICE_TIMEOUT, writer.write_msg(&ended_by_host())).await;
            return Ok(());
        }
    };
    if !caps.codecs.contains(&Codec::H264) {
        writer
            .write_msg(&ServerMsg::error(
                ERROR_NO_CODEC,
                "No video codec in common",
            ))
            .await?;
        anyhow::bail!("client advertises no codec this server speaks");
    }
    if !caps.chroma.contains(&ChromaMode::Dual420) && !caps.chroma.contains(&ChromaMode::Single420)
    {
        writer
            .write_msg(&ServerMsg::error(
                ERROR_NO_CHROMA,
                "No chroma mode in common",
            ))
            .await?;
        anyhow::bail!("client advertises no chroma mode this server speaks");
    }

    let instance = report_setup(
        &mut writer,
        shutdown.as_mut(),
        cfg.target.instance().context("find Hyprland instance"),
    )
    .await?;
    let output = report_setup(
        &mut writer,
        shutdown.as_mut(),
        setup_output(&instance, &cfg, &caps),
    )
    .await?;
    tracing::info!(output = %output.name, output.width, output.height, headless = output.is_headless(), "session output ready");

    let codec = Codec::H264;
    writer
        .write_msg(&ServerMsg::HelloAck {
            version: PROTOCOL_VERSION,
            session: SessionInfo {
                headless: output.is_headless(),
                output: output.name.clone(),
            },
            outputs: vec![ProtoOutput {
                name: output.name.clone(),
                width: output.width,
                height: output.height,
                scale_milli: (output.scale * 1000.0).round() as u32,
            }],
            features: features(),
        })
        .await?;
    let max_fps = cfg.max_fps;
    let ladder = Ladder::for_max_fps(max_fps);
    let start_fps = ladder.level().fps_cap.min(max_fps);
    let fps_cmd = start_fps;
    let (enc_ev_tx, mut enc_ev_rx) = mpsc::unbounded_channel();
    let started = EncoderWorker::start(
        WorkerStart {
            video_mode: cfg.video,
            capture_mode: cfg.capture,
            render_node: cfg.render_node.clone(),
            low_bandwidth: cfg.low_bandwidth,
            full_chroma: cfg.full_chroma,
            bitrate: cfg.bitrate,
            max_fps,
            caps: caps.clone(),
            output_size: (output.width, output.height),
            start_fps,
        },
        enc_ev_tx,
    );
    let (
        encoder,
        WorkerReady {
            pipeline,
            chroma,
            stream,
            encoder_max,
            ctl,
            settings,
        },
    ) = report_setup(&mut writer, shutdown.as_mut(), started).await?;
    // Pipelined behind HelloAck, never waited on: the Pong seeds the
    // round-trip estimate, usually before the first frame ack arrives.
    writer.write_msg(&ServerMsg::Ping { t: now_ms() }).await?;
    writer
        .write_msg(&stream_config(
            codec, chroma, pipeline, &output, stream, stream, start_fps,
        ))
        .await?;

    let (cap_tx, mut cap_rx) = mpsc::unbounded_channel();
    // The GPU tier imports the captured dmabuf, so it cannot take the wl_shm
    // ring the CPU tier falls back to when no linear dmabuf is offered.
    let allow_shm = pipeline != VideoPipeline::Gpu;
    let capturer = report_setup(
        &mut writer,
        shutdown.as_mut(),
        start_capture(
            &cfg.target,
            &output.name,
            &cfg.render_node,
            cfg.capture,
            allow_shm,
            output.is_headless(),
            cap_tx,
        ),
    )
    .await?;

    let input = report_setup(
        &mut writer,
        shutdown.as_mut(),
        start_input(&cfg.target, &output.name, &keymap),
    )
    .await?;
    input.send(output.logical_extent()).ok();
    if output.is_headless() {
        // Focus follows the pointer, so put it on the new screen right away:
        // otherwise the first launched window lands on the remote's own screen.
        let InputCmd::SetExtent { width, height } = output.logical_extent() else {
            unreachable!()
        };
        input
            .send(InputCmd::Motion {
                x: width as f64 / 2.0,
                y: height as f64 / 2.0,
            })
            .ok();
    }

    let (clip_ev_tx, mut clip_ev_rx) = mpsc::unbounded_channel::<ClipboardEvent>();
    let compositor_clipboard = Clipboard::start(
        cfg.target.clone(),
        Box::new(move |ev| {
            let _ = clip_ev_tx.send(ev);
        }),
    )
    .map_err(|e| tracing::warn!(error = %e, "clipboard bridge unavailable"))
    .ok();
    let (clip_out_tx, mut clip_out_rx) = outbound_channel();
    let (report_tx, cancel_rx) = notify::start();
    let jobs = Jobs::new(move |id, progress| {
        let _ = report_tx.send((id, progress));
    });
    notify::forward_cancels(cancel_rx, jobs.clone());
    let clipboard = Bridge::new(
        Transfers::new(clip_out_tx, Side::Server),
        jobs,
        compositor_clipboard,
    );

    let mut msg_rx = spawn_reader(reader);
    let (writer, mut write_reports) = Writer::spawn(writer);

    capturer.request_frame().ok();
    let first_frame_deadline =
        tokio::time::Instant::from_std(Instant::now() + FIRST_FRAME_DEADLINE);
    let mut clip_open = true;
    let mut session = Session {
        writer,
        pipeline,
        encoder,
        frames: FrameQueue::new(Instant::now()),
        instance,
        output: ServedOutput {
            output,
            capturer: Some(capturer),
            input: Some(input),
        },
        stream,
        encoder_max,
        require_shm: false,
        client_extent: (caps.max_width, caps.max_height),
        caps,
        link: LinkEstimator::new(),
        ctl,
        codec,
        chroma,
        settings,
        capture_asked: true,
        blocked_noted: false,
        frame_id: 0,
        max_fps,
        fps_cmd,
        encode_us: 0.0,
        next_send_at: Instant::now(),
        recaptured: false,
        ladder,
        base_stream: stream,
        base_chroma: chroma,
        sent_fps_cap: start_fps,
        cursor_shape_id: 0,
    };

    loop {
        let flow = tokio::select! {
            msg = msg_rx.recv() => match msg {
                Some(Inbound::Msg(msg)) => session.on_client_msg(msg).await?,
                Some(Inbound::Clipboard(msg, payload)) => {
                    // A host copy already queued counts before a client offer that crossed it.
                    while let Ok(ev) = clip_ev_rx.try_recv() {
                        clipboard.on_compositor_event(ev);
                    }
                    clipboard.on_peer_msg(msg, payload);
                    ControlFlow::Continue(())
                }
                None => {
                    tracing::info!("client disconnected");
                    ControlFlow::Break(())
                }
            },
            // A signal during setup waits here too, so it also ends in order.
            () = &mut shutdown => {
                tracing::info!("session ended by signal");
                session.writer.send(ended_by_host(), Vec::new());
                if !session.writer.drain(&mut write_reports, END_NOTICE_TIMEOUT).await {
                    tracing::warn!("cannot tell the client that the host ended the session");
                }
                ControlFlow::Break(())
            }
            out = clip_out_rx.recv() => {
                if let Some((msg, payload)) = out {
                    session.writer.send(ServerMsg::from(msg), vec![payload.to_vec()]);
                }
                ControlFlow::Continue(())
            }
            // Disarmed once the sender is gone (clipboard bridge failed or
            // ended), or a closed channel would keep this arm always ready.
            ev = clip_ev_rx.recv(), if clip_open => {
                match ev {
                    Some(ev) => clipboard.on_compositor_event(ev),
                    None => clip_open = false,
                }
                ControlFlow::Continue(())
            }
            ev = cap_rx.recv() => session.on_capture(ev)?,
            ev = enc_ev_rx.recv() => session.on_encode_event(ev)?,
            report = write_reports.recv() => {
                let elapsed = report.context("writer task ended")??;
                // A write that took longer than a frame interval means the
                // socket, not the byte cap, was the bottleneck.
                if elapsed > session.frame_interval() {
                    session.ctl.note_writer_blocked();
                }
                ControlFlow::Continue(())
            }
            // The one-shot first-frame rescue: a static screen produces no
            // damage, so the capture never completes; retry it once with
            // full damage.
            _ = tokio::time::sleep_until(first_frame_deadline),
                if session.frame_id == 0 && !session.frames.in_flight && !session.recaptured =>
            {
                tracing::info!("no first frame yet; recapturing with full damage");
                session.recaptured = true;
                session.capturer().recapture().ok();
                ControlFlow::Continue(())
            }
            // The refinement timer: fires when the screen is still and the
            // last frame can be re-encoded toward sharp.
            _ = tokio::time::sleep_until(tokio::time::Instant::from_std(session.refine_wake())),
                if session.can_refine() =>
            {
                ControlFlow::Continue(())
            }
            // The pace timer: fires when a frame waits only on the cadence.
            // The guard must not test the deadline itself, or the arm would
            // disarm exactly while waiting for it.
            _ = tokio::time::sleep_until(tokio::time::Instant::from_std(session.next_send_at)),
                if !session.frames.in_flight && session.frames.pending.is_some() && session.link_has_room() =>
            {
                ControlFlow::Continue(())
            }
        };
        if flow.is_break() {
            break;
        }
        session.pump_encoder()?;
    }

    // Dropping the session ends it in order; see `impl Drop for Session`.
    drop(session);
    Ok(())
}

/// Read the client's Hello and check its protocol version.
async fn handshake<R, W>(
    reader: &mut Framed<R>,
    writer: &mut Framed<W>,
) -> Result<(String, ClientCaps)>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    match reader.read_msg::<Greeting>().await.context("read Hello")? {
        Greeting::Hello { keymap, caps } => {
            tracing::debug!(features = ?caps.features, "client features");
            Ok((keymap, caps))
        }
        Greeting::OtherVersion(version) => {
            let message = version_mismatch(version, PROTOCOL_VERSION);
            writer
                .write_msg(&ServerMsg::error(ERROR_VERSION, message))
                .await?;
            anyhow::bail!("{message}: client protocol {version}, server {PROTOCOL_VERSION}");
        }
    }
}

fn ended_by_host() -> ServerMsg {
    ServerMsg::error(ERROR_ENDED_BY_HOST, "The host ended the session")
}

/// Pass a setup step's result through, first telling the client why the
/// session cannot start when the step failed; otherwise all the client sees
/// is the connection closing. A signal that arrived during setup is the
/// reason given, so the client does not reconnect.
async fn report_setup<T, W, S>(
    writer: &mut Framed<W>,
    shutdown: Pin<&mut S>,
    step: Result<T>,
) -> Result<T>
where
    W: AsyncWrite + Unpin,
    S: Future<Output = ()>,
{
    if let Err(e) = &step {
        // Yielding lets the runtime take in a signal setup kept it from seeing.
        let ended = tokio::select! {
            biased;
            () = shutdown => true,
            () = tokio::task::yield_now() => false,
        };
        let notice = if ended {
            ended_by_host()
        } else {
            ServerMsg::error(ERROR_SETUP, format!("{e:#}"))
        };
        // The session ends either way, so a failed write changes nothing.
        let _ = writer.write_msg(&notice).await;
    }
    step
}

/// What the reader task hands the session.
enum Inbound {
    Msg(ClientMsg),
    /// A clipboard message with the chunk that followed it (empty otherwise).
    Clipboard(ClipboardMsg, Bytes),
}

/// Drain the socket on its own task so a burst of input (a mouse drag) can
/// never starve frame capture and a blocked write can never block reads.
/// Clipboard chunks are read here so the socket stays framed.
fn spawn_reader<R>(mut reader: Framed<R>) -> UnboundedReceiver<Inbound>
where
    R: AsyncRead + Unpin + 'static,
{
    let (msg_tx, msg_rx) = mpsc::unbounded_channel();
    tokio::task::spawn_local(async move {
        loop {
            let msg = match reader.read_msg::<ClientMsg>().await {
                Ok(m) => m,
                Err(gliff_transport::Error::Closed) => break,
                Err(e) => {
                    tracing::warn!(error = %e, "cannot read from the client");
                    break;
                }
            };
            let inbound = match msg.into_clipboard() {
                Err(msg) => Inbound::Msg(msg),
                Ok(clip) => {
                    let payload = match &clip {
                        ClipboardMsg::Data { data_len, .. } if *data_len as usize <= CHUNK => {
                            match reader.read_payload(*data_len).await {
                                Ok(b) => b,
                                Err(_) => break,
                            }
                        }
                        ClipboardMsg::Data { .. } => break,
                        _ => Bytes::new(),
                    };
                    Inbound::Clipboard(clip, payload)
                }
            };
            if msg_tx.send(inbound).is_err() {
                break;
            }
        }
    });
    msg_rx
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EncodeOutcome {
    Send,
    Superseded,
}

struct FrameQueue<F> {
    /// The newest captured frame not yet encoded.
    pending: Option<F>,
    /// The last frame that went out, kept for still-picture refinement and
    /// for the keyframe after a ladder step on a static screen. It pins one
    /// capture ring slot, which the ring's extra buffer pays for.
    last_frame: Option<F>,
    in_flight: bool,
    generation: u64,
    want_keyframe: bool,
    /// Refinement passes spent on `last_frame`.
    refines: u8,
    next_refine_at: Instant,
}

impl<F> FrameQueue<F> {
    fn new(now: Instant) -> Self {
        Self {
            pending: None,
            last_frame: None,
            in_flight: false,
            generation: 0,
            want_keyframe: true,
            refines: MAX_REFINES,
            next_refine_at: now,
        }
    }

    fn on_capture(&mut self, frame: F) {
        self.pending = Some(frame);
    }

    fn schedule_keyframe_now(&mut self, now: Instant) {
        if self.want_keyframe && self.pending.is_none() && self.last_frame.is_some() {
            self.refines = 0;
            self.next_refine_at = now;
        }
    }

    fn on_request_keyframe(&mut self, now: Instant) {
        self.want_keyframe = true;
        // A still screen has no capture pending, so answer with the
        // kept frame instead of waiting for the screen to change.
        self.schedule_keyframe_now(now);
    }

    fn on_reconfigured(&mut self, now: Instant) {
        self.generation += 1;
        // `pending` stays: a captured frame is output-sized, and a
        // ladder change does not touch the output. Dropping it here
        // would freeze the screen on its previous content whenever a
        // step lands just before the screen goes still (the pump's
        // matches_output check handles real output changes).
        self.want_keyframe = true;
        // The kept still frame produces the new config's keyframe at
        // once, even when nothing changes on screen.
        self.refines = 0;
        self.next_refine_at = now;
    }

    fn clear_for_shm_fallback(&mut self) {
        self.pending = None;
        self.last_frame = None;
        self.refines = MAX_REFINES;
        self.want_keyframe = true;
    }

    fn can_refine(&self) -> bool {
        !self.in_flight
            && self.pending.is_none()
            && self.last_frame.is_some()
            && self.refines < MAX_REFINES
    }

    fn take_ready(
        &mut self,
        now: Instant,
        matches_output: impl Fn(&F) -> bool,
    ) -> Option<(F, bool)> {
        if self.in_flight {
            return None;
        }
        if let Some(frame) = self.pending.take() {
            // A frame captured before a resize took effect is stale.
            if matches_output(&frame) {
                return Some((frame, false));
            }
        } else if now >= self.next_refine_at && self.refines < MAX_REFINES {
            // Re-encode the same buffer (import-cache hit) so a frame that
            // arrived soft under a low budget converges to sharp while
            // nothing changes on screen.
            if let Some(frame) = self.last_frame.take() {
                if matches_output(&frame) {
                    return Some((frame, true));
                }
            }
        }
        None
    }

    fn begin_encode(&mut self) -> (bool, u64) {
        let force_keyframe = std::mem::take(&mut self.want_keyframe);
        self.in_flight = true;
        (force_keyframe, self.generation)
    }

    fn on_encoded(
        &mut self,
        frame: F,
        is_refine: bool,
        generation: u64,
        keep: bool,
        converged: bool,
        now: Instant,
    ) -> EncodeOutcome {
        self.in_flight = false;
        if generation != self.generation {
            if keep {
                if !is_refine && self.pending.is_none() {
                    self.pending = Some(frame);
                } else if self.last_frame.is_none() {
                    self.last_frame = Some(frame);
                }
            }
            self.schedule_keyframe_now(now);
            return EncodeOutcome::Superseded;
        }
        if is_refine {
            self.refines += 1;
            self.next_refine_at = now + REFINE_EVERY;
            if converged {
                // Converged: keep the frame for ladder steps, stop spending
                // link on it.
                self.refines = MAX_REFINES;
            }
        } else {
            self.refines = 0;
            self.next_refine_at = now + REFINE_EVERY;
        }
        if keep {
            // Keep the frame: an idle link refines the still picture toward
            // sharp, and a ladder step re-keyframes it at once.
            self.last_frame = Some(frame);
        }
        self.schedule_keyframe_now(now);
        EncodeOutcome::Send
    }
}

struct Session {
    writer: Writer,
    pipeline: VideoPipeline,
    encoder: EncoderWorker,
    frames: FrameQueue<CapturedFrame>,
    instance: hypr_ipc::Instance,
    output: ServedOutput<SessionOutput, Capturer, Input>,
    /// Encoded size. Equals the output size, except for a mirrored screen
    /// larger than the client's window, or any output larger than the
    /// encoder's maximum, which are scaled down to fit.
    stream: (u32, u32),
    /// The largest size the encoder accepts.
    encoder_max: (u32, u32),
    /// The CPU fallback has asked for a new ring; reject queued dmabuf frames.
    require_shm: bool,
    caps: ClientCaps,
    /// The client's last reported window size, so a mirrored output that
    /// changes mode can be refitted to the window.
    client_extent: (u32, u32),
    link: LinkEstimator,
    ctl: RateController,
    codec: Codec,
    chroma: ChromaMode,
    settings: EncoderSettings,
    capture_asked: bool,
    /// The pending frame has already counted as blocked for the rate
    /// controller.
    blocked_noted: bool,
    frame_id: u64,
    max_fps: u32,
    /// The one commanded cadence: the pace timer and the encoder's
    /// programmed frame rate both use it.
    fps_cmd: u32,
    /// Smoothed encode time, for the sustainable-fps clamp.
    encode_us: f64,
    /// The pace slot for the next frame.
    next_send_at: Instant,
    /// The one-shot first-frame recapture has fired.
    recaptured: bool,
    /// Quality levels the link rate picks from: fps first, then chroma,
    /// then resolution.
    ladder: Ladder,
    /// The full-quality fit size (the client's view); the active stream is
    /// this scaled by the ladder level.
    base_stream: (u32, u32),
    /// The chroma the handshake negotiated; a ladder level may reduce the
    /// active `chroma` to Single420.
    base_chroma: ChromaMode,
    /// The fps cap in the last StreamConfig, so a pace-only level change
    /// still reaches the client.
    sent_fps_cap: u32,
    cursor_shape_id: u32,
}

/// Still-picture refinement: at most this many re-encodes of an unchanged
/// frame, at least this far apart.
const MAX_REFINES: u8 = 8;
const REFINE_EVERY: Duration = Duration::from_millis(200);
/// A static screen produces no damage and so no first frame; after this
/// long the capture is torn down and retried once with full damage.
const FIRST_FRAME_DEADLINE: Duration = Duration::from_millis(700);
/// How long a session the host ends waits for the client to take the notice,
/// so a dead link cannot hold the exit.
const END_NOTICE_TIMEOUT: Duration = Duration::from_millis(500);

impl Session {
    async fn on_client_msg(&mut self, msg: ClientMsg) -> Result<ControlFlow<()>> {
        match msg {
            ClientMsg::Bye => return Ok(ControlFlow::Break(())),
            ClientMsg::FrameAck { frame_id, .. } => {
                let now = Instant::now();
                self.link.on_ack(now, frame_id);
                if let Some(reason) = self.ctl.on_ack(now, &mut self.link) {
                    tracing::debug!(
                        ?reason,
                        target = self.ctl.target(),
                        fps_cmd = self.fps_cmd,
                        rate_mbit = self
                            .link
                            .rate_max_bps(now)
                            .map(|r| format!("{:.2}", r / 1e6)),
                        queueing_ms = self.link.base_rtt_ms(now).map(|b| format!("{b:.0}")),
                        mdev_ms = format!("{:.0}", self.link.mdev_ms()),
                        inflight = self.link.inflight_bytes(),
                        cap = self.link.cap_bytes(now, self.ctl.is_slow_start()),
                        "rate changed"
                    );
                    self.apply_rate();
                }
                if self.frames.pending.is_none() && self.link.inflight_bytes() == 0 {
                    self.ctl.note_idle(now);
                }
                let dual = self.base_chroma == ChromaMode::Dual420;
                let can_drop_aux = self.can_drop_aux();
                let pixels = self.base_stream.0 as u64 * self.base_stream.1 as u64;
                if let Some(level) = self.ladder.consider(
                    now,
                    &self.link,
                    self.ctl.is_slow_start(),
                    self.ctl.congested_recently(now),
                    pixels,
                    dual,
                    can_drop_aux,
                    self.max_fps,
                ) {
                    tracing::info!(
                        level,
                        fps_cap = self.fps_cap(),
                        rate_mbit = self
                            .link
                            .rate_max_bps(now)
                            .map(|r| format!("{:.2}", r / 1e6)),
                        delivered_fps = format!("{:.1}", self.link.delivered_fps(now)),
                        "ladder step"
                    );
                    if self.apply_stream_params()? {
                        self.send_config();
                    }
                }
            }
            ClientMsg::RequestKeyframe => {
                self.frames.on_request_keyframe(Instant::now());
            }
            ClientMsg::Key { keycode, pressed } => self.inject(InputCmd::Key {
                code: keycode,
                pressed,
            }),
            ClientMsg::PointerMotion { x, y } => self.inject(InputCmd::Motion { x, y }),
            ClientMsg::PointerButton { button, pressed } => {
                self.inject(InputCmd::Button { button, pressed })
            }
            ClientMsg::PointerAxis {
                axis,
                value,
                discrete,
                stop,
            } => {
                let axis = match axis {
                    gliff_proto::Axis::Vertical => InAxis::Vertical,
                    gliff_proto::Axis::Horizontal => InAxis::Horizontal,
                };
                self.inject(InputCmd::Axis {
                    axis,
                    value,
                    discrete,
                    stop,
                })
            }
            ClientMsg::Resize {
                width,
                height,
                scale,
            } => self.resize(width, height, scale).await?,
            ClientMsg::Ping { t } => self.writer.send(
                ServerMsg::Pong {
                    t,
                    server_now_ms: now_ms(),
                },
                Vec::new(),
            ),
            ClientMsg::Pong { t } => {
                let rtt_ms = now_ms().saturating_sub(t) as f64;
                self.link.seed_rtt(Instant::now(), rtt_ms);
            }
            // The reader task routes clipboard messages to the Bridge.
            ClientMsg::ClipboardData { .. }
            | ClientMsg::ClipboardOffer { .. }
            | ClientMsg::ClipboardRequest { .. }
            | ClientMsg::ClipboardAck { .. }
            | ClientMsg::ClipboardAbort { .. } => {}
            ClientMsg::Keymap { keymap } if !keymap.is_empty() => {
                tracing::debug!(bytes = keymap.len(), "client keymap changed");
                self.inject(InputCmd::SetKeymap(keymap))
            }
            ClientMsg::Keymap { .. } => {}
            ClientMsg::Locks { caps, num } => {
                tracing::debug!(caps, num, "client locks");
                self.inject(InputCmd::SetLocks { caps, num })
            }
            ClientMsg::Hello { .. } => anyhow::bail!("unexpected second Hello"),
        }
        Ok(ControlFlow::Continue(()))
    }

    /// Forward an input event; a dead input thread ends the session elsewhere.
    fn inject(&self, cmd: InputCmd) {
        if let Some(input) = &self.output.input {
            let _ = input.send(cmd);
        }
    }

    fn capturer(&self) -> &Capturer {
        self.output
            .capturer
            .as_ref()
            .expect("the capturer lives until the session drops")
    }

    /// Resize a headless output to the client's window at the client's
    /// scale, so the remote UI renders at the client's DPI, within the size
    /// it declared in Hello and the server's cap, and restart the encoder
    /// at the new size.
    async fn resize(&mut self, width: u32, height: u32, scale: f32) -> Result<()> {
        let width = width.min(self.caps.max_width) & !1;
        let height = height.min(self.caps.max_height) & !1;
        let scale = if scale.is_finite() {
            scale.clamp(0.5, 4.0)
        } else {
            1.0
        };
        if width < 320 || height < 240 {
            return Ok(());
        }
        self.client_extent = (width, height);
        if !self.output.is_headless() {
            return self.fit_mirror(width, height);
        }
        let (width, height) = headless_target(width, height, scale);
        let same_size = (width, height) == (self.output.width, self.output.height);
        let same_scale = (scale - self.output.scale).abs() < 0.01;
        if same_size && same_scale {
            return Ok(());
        }
        tracing::info!(width, height, scale, "resizing headless output");
        if let Err(e) = set_headless_mode(
            &self.instance,
            &self.output.name,
            width,
            height,
            self.max_fps,
            scale,
        ) {
            tracing::warn!(error = %e, "could not resize the headless output");
            return Ok(());
        }
        // Hyprland applies the mode asynchronously and may round the scale
        // so the logical size is whole; wait for it and use what it chose.
        let applied = self.wait_for_mode(width, height, scale).await;
        if !same_size {
            let base = EncoderSettings::fit_extent(width, height, self.encoder_max);
            if base != (width, height) {
                tracing::info!(
                    width = base.0,
                    height = base.1,
                    "scaling the stream to the encoder maximum"
                );
            }
            let old_base = self.base_stream;
            let (old_w, old_h) = (self.output.width, self.output.height);
            self.base_stream = base;
            self.output.width = width;
            self.output.height = height;
            if !self.apply_stream_params()? {
                // Keep streaming at the old size rather than end the session.
                self.base_stream = old_base;
                self.output.width = old_w;
                self.output.height = old_h;
                let s = self.output.scale;
                set_headless_mode(
                    &self.instance,
                    &self.output.name,
                    old_w,
                    old_h,
                    self.max_fps,
                    s,
                )
                .ok();
                self.wait_for_mode(old_w, old_h, s).await;
                self.inject(self.output.logical_extent());
                return Ok(());
            }
        }
        self.output.scale = applied;
        self.inject(self.output.logical_extent());
        self.send_config();
        Ok(())
    }

    /// A mirrored screen keeps its size; when it is larger than the client's
    /// window the stream is scaled down to fit (never up), so the link and
    /// the decoder carry only what the window can show.
    fn fit_mirror(&mut self, win_w: u32, win_h: u32) -> Result<()> {
        let (ow, oh) = (self.output.width as f64, self.output.height as f64);
        let fit = (win_w as f64 / ow).min(win_h as f64 / oh).min(1.0);
        let base = EncoderSettings::fit_extent(
            ((ow * fit).round() as u32).max(2) & !1,
            ((oh * fit).round() as u32).max(2) & !1,
            self.encoder_max,
        );
        if base == self.base_stream {
            return Ok(());
        }
        tracing::info!(
            width = base.0,
            height = base.1,
            "scaling the mirrored screen to the window"
        );
        let old_base = self.base_stream;
        self.base_stream = base;
        if self.apply_stream_params()? {
            self.send_config();
        } else {
            self.base_stream = old_base;
        }
        Ok(())
    }

    /// Poll until the output reports the requested mode (Hyprland applies it
    /// asynchronously and may round the scale), for up to half a second,
    /// without blocking the session. Returns the scale in effect.
    async fn wait_for_mode(&self, width: u32, height: u32, scale: f32) -> f32 {
        let mut seen = None;
        for _ in 0..10 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let Ok(mons) = self.instance.monitors() else {
                continue;
            };
            if let Some(m) = mons
                .iter()
                .find(|m| m.name == self.output.name && m.width == width && m.height == height)
            {
                seen = Some(m.scale);
                if (m.scale - scale).abs() < 0.15 {
                    return m.scale;
                }
            }
        }
        seen.unwrap_or(scale)
    }

    fn on_capture(&mut self, ev: Option<Incoming>) -> Result<ControlFlow<()>> {
        match ev {
            Some(Incoming::Frame(image)) => {
                if self.require_shm && !image.buffer.is_shm() {
                    return Ok(ControlFlow::Continue(()));
                }
                let size = image.extent();
                if !self.output.is_headless() && size != (self.output.width, self.output.height) {
                    self.output.width = size.0;
                    self.output.height = size.1;
                    if let Some(monitor) = self
                        .instance
                        .monitors()?
                        .iter()
                        .find(|m| m.name == self.output.name)
                    {
                        self.output.scale = monitor.scale;
                    }
                    self.inject(self.output.logical_extent());
                    let previous_stream = self.stream;
                    self.fit_mirror(self.client_extent.0, self.client_extent.1)?;
                    if self.stream == previous_stream {
                        // Same fitted size, but the output (and so the
                        // effective scale) changed: tell the client and
                        // restart from a keyframe.
                        self.send_config();
                        self.frames.want_keyframe = true;
                    }
                    tracing::info!(width = size.0, height = size.1, "mirrored output resized");
                }
                self.frames.on_capture(image);
                self.blocked_noted = false;
                self.capturer().request_frame().ok();
                self.capture_asked = true;
            }
            Some(Incoming::Cursor {
                width,
                height,
                hot_x,
                hot_y,
                argb,
            }) => {
                self.cursor_shape_id += 1;
                let msg = ServerMsg::CursorShape {
                    id: self.cursor_shape_id,
                    width,
                    height,
                    hot_x,
                    hot_y,
                    argb_len: argb.len() as u32,
                };
                self.writer.send(msg, vec![argb]);
            }
            Some(Incoming::CursorPos { x, y, visible }) => {
                self.writer.send(
                    ServerMsg::CursorPos {
                        x,
                        y,
                        shape_id: self.cursor_shape_id,
                        visible,
                    },
                    Vec::new(),
                );
            }
            Some(Incoming::Stopped) => {
                tracing::warn!("capture stopped");
                return Ok(ControlFlow::Break(()));
            }
            Some(Incoming::Error(e)) => {
                tracing::error!(error = %e, "capture error");
                return Ok(ControlFlow::Break(()));
            }
            None => return Ok(ControlFlow::Break(())),
        }
        Ok(ControlFlow::Continue(()))
    }

    fn pump_encoder(&mut self) -> Result<()> {
        let now = Instant::now();
        // Only a wait on the byte cap is congestion; count it once per
        // frame. A wait on the pace timer or the writer queue is not (the
        // writer has its own report-duration signal).
        if self.frames.pending.is_some()
            && !self.blocked_noted
            && self.writer.video_ready()
            && !self.byte_cap_has_room(now)
        {
            self.ctl.note_blocked_at_cap();
            self.blocked_noted = true;
        }
        if self.link_has_room() && now >= self.next_send_at {
            let output_size = (self.output.width, self.output.height);
            if let Some((frame, is_refine)) =
                self.frames.take_ready(now, |f| f.extent() == output_size)
            {
                self.dispatch_encode(frame, is_refine, now)?;
            }
        }
        // Keep one capture request outstanding even while blocked: a newer
        // frame replaces `pending` (latest wins), so the frame that finally
        // goes out on a slow link is current, not as old as the stall.
        if !self.capture_asked {
            self.capturer().request_frame().ok();
            self.capture_asked = true;
        }
        Ok(())
    }

    fn dispatch_encode(
        &mut self,
        frame: CapturedFrame,
        is_refine: bool,
        submitted_at: Instant,
    ) -> Result<()> {
        // A resize can make GBM allocation fail after GPU encoding has
        // already succeeded. Switch tiers before importing the shm frame.
        if frame.buffer.is_shm() && self.pipeline == VideoPipeline::Gpu {
            tracing::warn!("capture fell back to wl_shm; falling back to the CPU pipeline");
            self.fall_back_to_cpu()?;
        }
        let (force_keyframe, generation) = self.frames.begin_encode();
        let was_blocked = !is_refine && std::mem::take(&mut self.blocked_noted);
        self.encoder.encode(EncodeJob {
            frame,
            stream: self.stream,
            force_keyframe,
            is_refine,
            was_blocked,
            submitted_at,
            generation,
        })
    }

    fn on_encode_event(&mut self, ev: Option<EncodeEvent>) -> Result<ControlFlow<()>> {
        match ev {
            Some(EncodeEvent::Encoded {
                frame,
                encoded,
                enc_us,
                is_refine,
                was_blocked,
                submitted_at,
                generation,
            }) => {
                let now = Instant::now();
                let total = encoded.main.len() + encoded.aux.as_ref().map_or(0, Vec::len);
                let keep =
                    self.matches_output(&frame) && !(self.require_shm && !frame.buffer.is_shm());
                let converged = is_refine && (total as f64) < self.refined_done_bytes();
                if self
                    .frames
                    .on_encoded(frame, is_refine, generation, keep, converged, now)
                    == EncodeOutcome::Superseded
                {
                    return Ok(ControlFlow::Continue(()));
                }
                let (width, height) = self.stream;
                let aux = encoded.aux.unwrap_or_default();
                let msg = ServerMsg::VideoFrame {
                    frame_id: self.frame_id,
                    pts_us: now_ms() * 1000,
                    keyframe: encoded.keyframe,
                    damage: vec![Rect {
                        x: 0,
                        y: 0,
                        width: width as i32,
                        height: height as i32,
                    }],
                    data_len: encoded.main.len() as u32,
                    aux_len: aux.len() as u32,
                };
                tracing::debug!(
                    frame_id = self.frame_id,
                    key = encoded.keyframe,
                    main = encoded.main.len(),
                    aux = aux.len(),
                    enc_us,
                    inflight_bytes = self.link.inflight_bytes(),
                    "queued frame"
                );
                // A frame that neither waited on the byte cap nor fills the pipe is
                // app-limited: its delivery rate reflects the content (a quiet
                // screen codes tiny frames), not what the link could carry. Such
                // samples may only raise the rate estimate.
                let cap = self.link.cap_bytes(now, self.ctl.is_slow_start());
                let app_limited = is_refine
                    || (!was_blocked
                        && self.link.inflight_bytes() + total as u64 + self.link.est_frame_bytes()
                            <= cap);
                self.writer.send(msg, vec![encoded.main, aux]);
                self.ctl.note_frame_sent(now);
                self.link
                    .on_sent(submitted_at, self.frame_id, total, app_limited);
                self.note_encode_time(enc_us as f64);
                // Pace from the encode start so a slow encode adds no extra wait;
                // advance the slot when on cadence so tokio's ~1 ms deadline rounding
                // cannot drift 60 fps down to ~57 fps, and re-anchor after a stall or
                // idle gap so resuming never sends a burst.
                let interval = self.frame_interval();
                self.next_send_at = advance_pace_slot(self.next_send_at, submitted_at, interval);
                self.frame_id += 1;
                if is_refine && !converged {
                    tracing::debug!(
                        bytes = total,
                        n = self.frames.refines,
                        "refined still frame"
                    );
                }
                Ok(ControlFlow::Continue(()))
            }
            Some(EncodeEvent::FirstGpuEncodeFailed(reason)) => {
                self.frames.in_flight = false;
                tracing::warn!(error = %reason, "the first GPU encode failed; falling back to the CPU pipeline");
                self.fall_back_to_cpu()?;
                // A tiled NVIDIA dmabuf cannot be read by the CPU. Replace
                // the capture ring and wait for a fresh shared-memory frame.
                self.require_shm = true;
                self.frames.clear_for_shm_fallback();
                self.encode_us = 0.0;
                self.capturer().use_shm()?;
                self.capture_asked = true;
                Ok(ControlFlow::Continue(()))
            }
            Some(EncodeEvent::Fatal(e)) => {
                self.frames.in_flight = false;
                Err(e)
            }
            None => {
                self.frames.in_flight = false;
                Err(self.encoder.join_error("encoder worker thread ended"))
            }
        }
    }

    /// Room on the link: no frame in the writer queue and the bytes in
    /// flight stay under the cap. The pace timer is checked separately.
    fn link_has_room(&self) -> bool {
        self.writer.video_ready() && self.byte_cap_has_room(Instant::now())
    }

    fn byte_cap_has_room(&self, now: Instant) -> bool {
        self.link.inflight_bytes() == 0
            || self.link.inflight_bytes() + self.link.est_frame_bytes()
                <= self.link.cap_bytes(now, self.ctl.is_slow_start())
    }

    fn frame_interval(&self) -> Duration {
        Duration::from_secs_f64(1.0 / self.fps_cmd.max(1) as f64)
    }

    /// A frame captured before a resize took effect is stale. The check is
    /// against the CAPTURE-native (output) size, never the fitted stream
    /// size: a mirrored capture keeps output dimensions while its stream is
    /// fitted smaller.
    fn matches_output(&self, frame: &CapturedFrame) -> bool {
        frame.extent() == (self.output.width, self.output.height)
    }

    /// A refinement pass that codes below this many bytes changed nothing
    /// worth sending: the still picture has converged.
    fn refined_done_bytes(&self) -> f64 {
        let streams = if self.chroma == ChromaMode::Dual420 {
            2.0
        } else {
            1.0
        };
        0.2 * self.ctl.budget_per_frame(self.fps_cmd) as f64 * streams / 8.0
    }

    /// When the refinement timer should next fire, bounded by the pace.
    fn refine_wake(&self) -> Instant {
        self.frames.next_refine_at.max(self.next_send_at)
    }

    fn can_refine(&self) -> bool {
        self.frames.can_refine() && self.link_has_room()
    }

    /// The ladder level's frame-rate ceiling, bounded by the session's.
    fn fps_cap(&self) -> u32 {
        self.ladder.level().fps_cap.min(self.max_fps)
    }

    /// A rung may only drop the auxiliary stream when the client can
    /// decode Single420; a Dual420-only client keeps both streams on every
    /// rung.
    fn can_drop_aux(&self) -> bool {
        self.caps.chroma.contains(&ChromaMode::Single420)
    }

    /// The chroma the current ladder level allows, within what the client
    /// advertised.
    fn active_chroma(&self) -> ChromaMode {
        if self.ladder.level().aux || !self.can_drop_aux() {
            self.base_chroma
        } else {
            ChromaMode::Single420
        }
    }

    /// One commanded cadence: the ladder's cap bounded by what the encoder
    /// can sustain.
    fn update_fps_cmd(&mut self) {
        let sustainable = if self.encode_us > 0.0 {
            (1e6 / (self.encode_us * 1.1)).clamp(5.0, self.max_fps as f64) as u32
        } else {
            self.max_fps
        };
        self.fps_cmd = self.fps_cap().min(sustainable).max(1);
    }

    /// Tell the client the active stream, view and fps cap.
    fn send_config(&mut self) {
        self.sent_fps_cap = self.fps_cap();
        self.writer.send(
            stream_config(
                self.codec,
                self.chroma,
                self.pipeline,
                &self.output,
                self.stream,
                self.base_stream,
                self.sent_fps_cap,
            ),
            Vec::new(),
        );
    }

    /// The single choke point for stream geometry: derive the active stream
    /// from the full-quality fit size (`base_stream`) and the ladder level.
    /// A change of size or chroma rebuilds the encoder; an fps-only change
    /// updates the rate without one. Returns false when the encoder
    /// rejected the geometry; the caller sends the StreamConfig on success.
    fn apply_stream_params(&mut self) -> Result<bool> {
        self.update_fps_cmd();
        let level = self.ladder.level();
        let chroma = self.active_chroma();
        let want = EncoderSettings::fit_extent(
            ((self.base_stream.0 as f32 * level.scale) as u32).max(2) & !1,
            ((self.base_stream.1 as f32 * level.scale) as u32).max(2) & !1,
            self.encoder_max,
        );
        if want == self.stream && chroma == self.chroma {
            self.apply_rate();
            return Ok(true);
        }
        let streams = if chroma == ChromaMode::Dual420 { 2 } else { 1 };
        self.ctl
            .reconfigure(want.0 as u64 * want.1 as u64, streams, self.max_fps);
        let settings = encoder_settings(
            want.0,
            want.1,
            self.ctl.stream_bitrate(),
            self.fps_cmd,
            self.ctl.vbv_ms(self.fps_cmd),
        );
        match self
            .encoder
            .reconfigure(settings.clone(), chroma == ChromaMode::Dual420)
        {
            Ok(()) => {
                tracing::info!(
                    width = want.0,
                    height = want.1,
                    ?chroma,
                    fps_cap = self.fps_cap(),
                    level = self.ladder.index(),
                    "stream reconfigured"
                );
                self.settings = settings;
                self.stream = want;
                self.chroma = chroma;
                self.frames.on_reconfigured(Instant::now());
                self.encode_us = 0.0;
                Ok(true)
            }
            Err(e) => {
                tracing::warn!(error = %e, width = want.0, height = want.1, "encoder rejected the size; keeping the current one");
                Ok(false)
            }
        }
    }

    /// Fold one encode's duration into the sustainable-fps estimate and
    /// re-apply the rate when the commanded cadence moved by more than 15%.
    fn note_encode_time(&mut self, enc_us: f64) {
        self.encode_us = if self.encode_us == 0.0 {
            enc_us
        } else {
            0.8 * self.encode_us + 0.2 * enc_us
        };
        let before = self.fps_cmd;
        self.update_fps_cmd();
        let moved = (self.fps_cmd as f64 - before as f64).abs() / before.max(1) as f64;
        if moved > 0.15 {
            self.apply_rate();
        } else {
            self.fps_cmd = before;
        }
    }

    /// Program the encoder with the current target at the commanded cadence,
    /// so bits per frame match the frames that really leave.
    fn apply_rate(&mut self) {
        let bitrate = self.ctl.stream_bitrate();
        let vbv = self.ctl.vbv_ms(self.fps_cmd);
        self.settings.bitrate = bitrate;
        self.settings.framerate = self.fps_cmd;
        self.settings.vbv_ms = vbv;
        self.encoder.set_rate(bitrate, self.fps_cmd, vbv);
    }

    /// Refit the stream for CPU encoding and notify the client before its
    /// first CPU frame. Used both for a failed first GPU encode and when a
    /// later capture-ring allocation falls back to shared memory.
    fn fall_back_to_cpu(&mut self) -> Result<()> {
        self.pipeline = VideoPipeline::Cpu;
        self.encoder_max = stream_limit(gliff_sw::Encoder::MAX_SIZE, &self.caps)?;
        self.base_stream =
            EncoderSettings::fit_extent(self.base_stream.0, self.base_stream.1, self.encoder_max);
        let level = self.ladder.level();
        self.stream = EncoderSettings::fit_extent(
            ((self.base_stream.0 as f32 * level.scale) as u32).max(2) & !1,
            ((self.base_stream.1 as f32 * level.scale) as u32).max(2) & !1,
            self.encoder_max,
        );
        let streams = if self.chroma == ChromaMode::Dual420 {
            2
        } else {
            1
        };
        self.ctl.reconfigure(
            self.stream.0 as u64 * self.stream.1 as u64,
            streams,
            self.max_fps,
        );
        self.settings = encoder_settings(
            self.stream.0,
            self.stream.1,
            self.ctl.stream_bitrate(),
            self.fps_cmd,
            self.ctl.vbv_ms(self.fps_cmd),
        );
        self.encoder
            .fall_back_to_cpu(self.settings.clone(), self.chroma == ChromaMode::Dual420)?;
        self.frames.on_reconfigured(Instant::now());
        self.encode_us = 0.0;
        self.send_config();
        Ok(())
    }
}

struct WorkerStart {
    video_mode: VideoMode,
    capture_mode: CaptureMode,
    render_node: PathBuf,
    low_bandwidth: bool,
    full_chroma: bool,
    bitrate: Option<u32>,
    max_fps: u32,
    caps: ClientCaps,
    output_size: (u32, u32),
    start_fps: u32,
}

struct WorkerReady {
    pipeline: VideoPipeline,
    chroma: ChromaMode,
    stream: (u32, u32),
    encoder_max: (u32, u32),
    ctl: RateController,
    settings: EncoderSettings,
}

struct EncodeJob {
    frame: CapturedFrame,
    stream: (u32, u32),
    force_keyframe: bool,
    is_refine: bool,
    was_blocked: bool,
    submitted_at: Instant,
    generation: u64,
}

enum EncodeCmd {
    Encode(EncodeJob),
    SetRate {
        bitrate: u32,
        framerate: u32,
        vbv_ms: u32,
    },
    Reconfigure {
        settings: EncoderSettings,
        dual: bool,
        reply: std::sync::mpsc::SyncSender<Result<()>>,
    },
    FallBackToCpu {
        settings: EncoderSettings,
        dual: bool,
        reply: std::sync::mpsc::SyncSender<Result<()>>,
    },
    Stop,
}

enum EncodeEvent {
    Encoded {
        frame: CapturedFrame,
        encoded: EncodedFrame,
        enc_us: u128,
        is_refine: bool,
        was_blocked: bool,
        submitted_at: Instant,
        generation: u64,
    },
    FirstGpuEncodeFailed(String),
    Fatal(anyhow::Error),
}

struct EncoderWorker {
    tx: std::sync::mpsc::Sender<EncodeCmd>,
    join: Option<std::thread::JoinHandle<()>>,
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

impl EncoderWorker {
    fn start(
        start: WorkerStart,
        ev_tx: UnboundedSender<EncodeEvent>,
    ) -> Result<(Self, WorkerReady)> {
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<EncodeCmd>();
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<WorkerReady>>(1);
        let join = std::thread::Builder::new()
            .name("gliff-encode".into())
            .spawn(move || {
                let video =
                    VideoTier::open(start.video_mode, start.capture_mode, &start.render_node);
                let on_gpu = matches!(video, VideoTier::Gpu(_));
                let opened = match VideoStart::open(video, &start) {
                    Ok(s) => Ok(s),
                    Err(e) if on_gpu => {
                        tracing::warn!(
                            error = %format!("{e:#}"),
                            "cannot start the GPU video pipeline; falling back to the CPU pipeline"
                        );
                        VideoStart::open(VideoTier::Cpu, &start)
                    }
                    Err(e) => Err(e),
                };
                let (mut video, mut encoder) = match opened {
                    Ok(vs) => {
                        let ready = WorkerReady {
                            pipeline: vs.video.pipeline(),
                            chroma: vs.chroma,
                            stream: vs.stream,
                            encoder_max: vs.encoder_max,
                            ctl: vs.ctl,
                            settings: vs.settings,
                        };
                        if init_tx.send(Ok(ready)).is_err() {
                            return;
                        }
                        (vs.video, vs.encoder)
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                let mut gpu_encoded = false;
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        EncodeCmd::Encode(job) => {
                            let t0 = Instant::now();
                            match encoder.encode(&job.frame, job.stream, job.force_keyframe) {
                                Ok(encoded) => {
                                    gpu_encoded = true;
                                    let enc_us = t0.elapsed().as_micros();
                                    if ev_tx
                                        .send(EncodeEvent::Encoded {
                                            frame: job.frame,
                                            encoded,
                                            enc_us,
                                            is_refine: job.is_refine,
                                            was_blocked: job.was_blocked,
                                            submitted_at: job.submitted_at,
                                            generation: job.generation,
                                        })
                                        .is_err()
                                    {
                                        break;
                                    }
                                }
                                Err(e) if matches!(video, VideoTier::Gpu(_)) && !gpu_encoded => {
                                    if ev_tx
                                        .send(EncodeEvent::FirstGpuEncodeFailed(format!("{e:#}")))
                                        .is_err()
                                    {
                                        break;
                                    }
                                }
                                Err(e) => {
                                    let _ = ev_tx.send(EncodeEvent::Fatal(e));
                                    break;
                                }
                            }
                        }
                        EncodeCmd::SetRate {
                            bitrate,
                            framerate,
                            vbv_ms,
                        } => encoder.set_rate(bitrate, framerate, vbv_ms),
                        EncodeCmd::Reconfigure {
                            settings,
                            dual,
                            reply,
                        } => {
                            let res = VideoEncoder::new(&video, &settings, dual).map(|fresh| {
                                encoder = fresh;
                            });
                            let _ = reply.send(res);
                        }
                        EncodeCmd::FallBackToCpu {
                            settings,
                            dual,
                            reply,
                        } => {
                            video = VideoTier::Cpu;
                            gpu_encoded = false;
                            let res = VideoEncoder::new(&video, &settings, dual).map(|fresh| {
                                encoder = fresh;
                            });
                            let _ = reply.send(res);
                        }
                        EncodeCmd::Stop => break,
                    }
                }
            })
            .context("spawn encoder thread")?;
        let mut worker = Self {
            tx: cmd_tx,
            join: Some(join),
        };
        let ready = match init_rx.recv() {
            Ok(res) => res?,
            Err(_) => return Err(worker.join_error("encoder thread died during startup")),
        };
        Ok((worker, ready))
    }

    fn join_error(&mut self, context: &str) -> anyhow::Error {
        if let Some(handle) = self.join.take() {
            if let Err(payload) = handle.join() {
                return anyhow::anyhow!("{context}: panicked: {}", panic_message(payload));
            }
        }
        anyhow::anyhow!("{context}: exited unexpectedly")
    }

    fn encode(&mut self, job: EncodeJob) -> Result<()> {
        if self.tx.send(EncodeCmd::Encode(job)).is_err() {
            return Err(self.join_error("cannot submit encode job"));
        }
        Ok(())
    }

    fn set_rate(&self, bitrate: u32, framerate: u32, vbv_ms: u32) {
        let _ = self.tx.send(EncodeCmd::SetRate {
            bitrate,
            framerate,
            vbv_ms,
        });
    }

    fn reconfigure(&mut self, settings: EncoderSettings, dual: bool) -> Result<()> {
        let (reply, rx) = std::sync::mpsc::sync_channel(1);
        if self
            .tx
            .send(EncodeCmd::Reconfigure {
                settings,
                dual,
                reply,
            })
            .is_err()
        {
            return Err(self.join_error("cannot send reconfigure to encoder"));
        }
        match rx.recv() {
            Ok(res) => res,
            Err(_) => Err(self.join_error("encoder thread died during reconfigure")),
        }
    }

    fn fall_back_to_cpu(&mut self, settings: EncoderSettings, dual: bool) -> Result<()> {
        let (reply, rx) = std::sync::mpsc::sync_channel(1);
        if self
            .tx
            .send(EncodeCmd::FallBackToCpu {
                settings,
                dual,
                reply,
            })
            .is_err()
        {
            return Err(self.join_error("cannot send CPU fallback to encoder"));
        }
        match rx.recv() {
            Ok(res) => res,
            Err(_) => Err(self.join_error("encoder thread died during CPU fallback")),
        }
    }

    fn stop(&mut self) {
        let _ = self.tx.send(EncodeCmd::Stop);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for EncoderWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

fn advance_pace_slot(next_send_at: Instant, started_at: Instant, interval: Duration) -> Instant {
    if started_at.saturating_duration_since(next_send_at) >= interval / 2 {
        started_at + interval
    } else {
        next_send_at + interval
    }
}

/// The selected video pipeline: Vulkan compute and VA-API on the GPU, or
/// OpenH264 on the CPU for machines without them.
enum VideoTier {
    Gpu(Arc<Gpu>),
    Cpu,
}

impl VideoTier {
    /// Open the requested tier. In `Gpu` mode a machine without Vulkan
    /// compute or a VA-API H.264 encoder falls back to the CPU instead of
    /// failing; a GPU whose encoder cannot then be created falls back in
    /// `VideoStart`, and one whose first encode fails in `encode_and_send`.
    fn open(mode: VideoMode, capture: CaptureMode, render_node: &std::path::Path) -> Self {
        if mode == VideoMode::Cpu {
            tracing::info!("using the CPU video pipeline as requested");
            return Self::Cpu;
        }
        if capture == CaptureMode::Shm {
            // Only the CPU pipeline can read a wl_shm frame.
            tracing::info!("using the CPU video pipeline for wl_shm capture");
            return Self::Cpu;
        }
        if !render_node.exists() {
            // Hyper-V guests have only a display node and no render node.
            tracing::warn!(render_node = %render_node.display(), "no render node; falling back to the CPU pipeline");
            return Self::Cpu;
        }
        match Gpu::open(Some(render_node)) {
            Ok(gpu) if gpu.can_encode() => {
                tracing::info!(gpu = %gpu.name, va = %gpu.va.vendor, encoder = gpu.encoder_api(), "using the GPU video pipeline");
                Self::Gpu(gpu)
            }
            Ok(gpu) => {
                let why = gpu
                    .va_caps
                    .can_encode()
                    .err()
                    .map(|e| e.to_string())
                    .unwrap_or_default();
                tracing::warn!(gpu = %gpu.name, %why, "no VA-API or Vulkan Video H.264 encoder; falling back to the CPU pipeline");
                Self::Cpu
            }
            Err(e) => {
                tracing::warn!(error = %e, "no usable GPU; falling back to the CPU pipeline");
                Self::Cpu
            }
        }
    }

    fn encoder_max(&self) -> Result<(u32, u32)> {
        match self {
            Self::Gpu(gpu) => Ok(Encoder::max_size(gpu)?),
            Self::Cpu => Ok(gliff_sw::Encoder::MAX_SIZE),
        }
    }

    fn pipeline(&self) -> VideoPipeline {
        match self {
            Self::Gpu(_) => VideoPipeline::Gpu,
            Self::Cpu => VideoPipeline::Cpu,
        }
    }
}

/// The tier-dependent choices a session starts with, settled by creating
/// the encoder they describe.
struct VideoStart {
    video: VideoTier,
    chroma: ChromaMode,
    stream: (u32, u32),
    encoder_max: (u32, u32),
    ctl: RateController,
    settings: EncoderSettings,
    encoder: VideoEncoder,
}

impl VideoStart {
    fn open(video: VideoTier, start: &WorkerStart) -> Result<Self> {
        // The CPU tier defaults to one 4:2:0 stream: dual-stream 4:4:4
        // doubles the encode work, which the CPU pays for where the GPU
        // does not. A preference only applies when the client advertises
        // the mode.
        let prefer_single =
            start.low_bandwidth || (matches!(video, VideoTier::Cpu) && !start.full_chroma);
        let chroma = if !start.caps.chroma.contains(&ChromaMode::Dual420)
            || (prefer_single && start.caps.chroma.contains(&ChromaMode::Single420))
        {
            ChromaMode::Single420
        } else {
            ChromaMode::Dual420
        };
        let encoder_max = stream_limit(
            video.encoder_max().context("query encoder limits")?,
            &start.caps,
        )?;
        let stream =
            EncoderSettings::fit_extent(start.output_size.0, start.output_size.1, encoder_max);
        if stream != start.output_size {
            tracing::info!(
                width = stream.0,
                height = stream.1,
                "scaling the stream to the encoder maximum"
            );
        }
        let streams = if chroma == ChromaMode::Dual420 { 2 } else { 1 };
        let ctl = RateController::new(
            stream.0 as u64 * stream.1 as u64,
            streams,
            start.max_fps,
            start.bitrate,
        );
        let settings = encoder_settings(
            stream.0,
            stream.1,
            ctl.stream_bitrate(),
            start.start_fps,
            ctl.vbv_ms(start.start_fps),
        );
        let encoder = VideoEncoder::new(&video, &settings, chroma == ChromaMode::Dual420)
            .context("create encoder")?;
        Ok(Self {
            video,
            chroma,
            stream,
            encoder_max,
            ctl,
            settings,
            encoder,
        })
    }
}

enum VideoEncoder {
    Gpu(Box<Encoder>),
    Cpu(Box<gliff_sw::Encoder>),
}

impl VideoEncoder {
    fn new(tier: &VideoTier, settings: &EncoderSettings, dual: bool) -> Result<Self> {
        match tier {
            VideoTier::Gpu(gpu) => Ok(Self::Gpu(Box::new(Encoder::new(
                gpu,
                settings.clone(),
                dual,
            )?))),
            VideoTier::Cpu => Ok(Self::Cpu(Box::new(gliff_sw::Encoder::new(
                gliff_sw::EncoderSettings {
                    width: settings.width,
                    height: settings.height,
                    bitrate: settings.bitrate,
                    framerate: settings.framerate,
                },
                dual,
            )?))),
        }
    }

    /// Change the CBR target, the frame rate it is spread over, and (GPU
    /// only) the rate-control buffer window, from the next frame on. The
    /// CPU encoder has no VBV knob; OpenH264 manages its own buffer. It
    /// also cannot change its rate live — every change re-creates the
    /// encoders and costs a keyframe — so `cpu_rebuild_due` paces the
    /// rebuilds: a congestion cut at once, other moves only when large and
    /// at most every two seconds.
    fn set_rate(&mut self, bitrate: u32, framerate: u32, vbv_ms: u32) {
        match self {
            Self::Gpu(enc) => enc.set_rate(bitrate, framerate, vbv_ms),
            Self::Cpu(enc) => {
                let s = enc.settings();
                if cpu_rebuild_due(
                    (s.bitrate, s.framerate),
                    (bitrate, framerate),
                    enc.rebuilt_at().elapsed(),
                ) {
                    enc.set_rate(bitrate, framerate);
                }
            }
        }
    }

    /// Encode a captured frame at `stream` size: the GPU imports the dmabuf
    /// and scales in its split shader; the CPU maps the buffer and scales
    /// the pixels before converting.
    fn encode(
        &mut self,
        frame: &CapturedFrame,
        stream: (u32, u32),
        force_keyframe: bool,
    ) -> Result<EncodedFrame> {
        match self {
            Self::Gpu(enc) => {
                anyhow::ensure!(
                    !frame.buffer.is_shm(),
                    "the GPU tier needs dmabuf capture, but capture fell back to wl_shm (no linear \
                     dmabuf, no dmabuf global or no render node); run with --video cpu"
                );
                let info = &frame.buffer.info;
                let fourcc = drm_fourcc::DrmFourcc::try_from(info.fourcc).map_err(|_| {
                    anyhow::anyhow!("capture fourcc {:#x} is not a DRM format", info.fourcc)
                })?;
                let plane = DmabufPlane {
                    fd: info.fd.as_fd(),
                    width: info.width,
                    height: info.height,
                    offset: info.planes[0].offset,
                    stride: info.planes[0].stride,
                    fourcc,
                    modifier: info.modifier,
                };
                // The import is cached per ring buffer; the generation changes
                // when the ring is reallocated (resize), so old imports are
                // never reused.
                let buffer_key = (frame.buffer.generation << 32) | frame.buffer.index as u64;
                Ok(enc.encode_dmabuf_transformed(
                    buffer_key,
                    &plane,
                    frame.transform,
                    force_keyframe,
                )?)
            }
            Self::Cpu(enc) => {
                let t0 = Instant::now();
                let image = frame.read_bgra()?;
                tracing::debug!(
                    read_us = t0.elapsed().as_micros(),
                    "read the captured frame"
                );
                let (w, h) = (stream.0 as usize, stream.1 as usize);
                let pixels = if (image.width, image.height) == (w, h) {
                    image.pixels
                } else {
                    gliff_proto::color::downscale_bgra(
                        &image.pixels,
                        image.width,
                        image.height,
                        w,
                        h,
                    )
                };
                let f = enc.encode_bgra(&pixels, force_keyframe)?;
                Ok(EncodedFrame {
                    main: f.main,
                    aux: f.aux,
                    keyframe: f.keyframe,
                })
            }
        }
    }
}

/// Blocking compositor IPC stays off the single-threaded streaming runtime.
/// One worker per headless output also prevents overlapping slow polls.
struct KeepAwake {
    stop: std::sync::mpsc::Sender<()>,
    cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    task: Option<std::thread::JoinHandle<()>>,
}

impl KeepAwake {
    fn start(instance: hypr_ipc::Instance, name: String) -> std::io::Result<Self> {
        Self::poll(Duration::from_secs(2), move |cancelled| {
            match instance.monitors() {
                Ok(mons) if mons.iter().any(|m| m.name == name && !m.dpms_status) => {
                    if let Err(e) = instance.set_dpms_if(&name, true, || {
                        !cancelled.load(std::sync::atomic::Ordering::Acquire)
                    }) {
                        tracing::warn!(error = %e, "could not switch the headless output on");
                    }
                }
                Ok(_) => {}
                Err(e) => tracing::debug!(error = %e, "cannot read the output's DPMS state"),
            }
        })
    }

    fn poll(
        every: Duration,
        mut check: impl FnMut(&std::sync::atomic::AtomicBool) + Send + 'static,
    ) -> std::io::Result<Self> {
        use std::sync::mpsc::{channel, RecvTimeoutError};
        let (stop, rx) = channel();
        let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let task_cancelled = cancelled.clone();
        let task = std::thread::Builder::new()
            .name("gliff-output-awake".into())
            .spawn(move || loop {
                if task_cancelled.load(std::sync::atomic::Ordering::Acquire) {
                    break;
                }
                check(&task_cancelled);
                if !matches!(rx.recv_timeout(every), Err(RecvTimeoutError::Timeout)) {
                    break;
                }
            })?;
        Ok(Self {
            stop,
            cancelled,
            task: Some(task),
        })
    }
}

impl Drop for KeepAwake {
    fn drop(&mut self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Release);
        let _ = self.stop.send(());
        if let Some(task) = self.task.take() {
            let _ = task.join();
        }
    }
}

// Runs before the fields drop, so held keys are released before the
// capture thread ends, as the threads and output in `ServedOutput` go after.
impl Drop for Session {
    fn drop(&mut self) {
        self.inject(InputCmd::ReleaseAll);
        self.encoder.stop();
    }
}

/// The output with the capture and input threads that use it. Dropping it
/// ends both threads before the output, on every exit from `run`, a `?`
/// return or an unwinding panic included.
struct ServedOutput<O, C, I> {
    output: O,
    /// `Some` until the drop.
    capturer: Option<C>,
    input: Option<I>,
}

impl<O, C, I> Drop for ServedOutput<O, C, I> {
    fn drop(&mut self) {
        // Hyprland 0.56 aborts if a cursor capture session is still alive
        // when its monitor is removed. `output` drops after this body.
        drop(self.capturer.take());
        drop(self.input.take());
    }
}

impl<O, C, I> Deref for ServedOutput<O, C, I> {
    type Target = O;
    fn deref(&self) -> &O {
        &self.output
    }
}

impl<O, C, I> DerefMut for ServedOutput<O, C, I> {
    fn deref_mut(&mut self) -> &mut O {
        &mut self.output
    }
}

/// The output being served. A created headless output is removed on drop, on
/// every exit path including a failure later in setup.
struct SessionOutput {
    name: String,
    /// Physical (captured) size.
    width: u32,
    height: u32,
    /// Output scale; the logical size the pointer works in is size / scale.
    scale: f32,
    headless: Option<hypr_ipc::Instance>,
    awake: Option<KeepAwake>,
    /// Keeps other sessions off a headless output's name until it is gone.
    _claim: Option<std::fs::File>,
}

impl SessionOutput {
    fn is_headless(&self) -> bool {
        self.headless.is_some()
    }

    /// The logical extent Hyprland exposes to clients and the virtual pointer.
    fn logical_extent(&self) -> InputCmd {
        let s = self.scale.max(0.5);
        InputCmd::SetExtent {
            width: (self.width as f32 / s).round().max(1.0) as u32,
            height: (self.height as f32 / s).round().max(1.0) as u32,
        }
    }
}

impl Drop for SessionOutput {
    fn drop(&mut self) {
        // Join the poller before removing its output, so every in-flight
        // DPMS request finishes while we still own the monitor.
        drop(self.awake.take());
        if let Some(instance) = &self.headless {
            let _ = instance.remove_output(&self.name);
        }
    }
}

fn stream_config(
    codec: Codec,
    chroma: ChromaMode,
    pipeline: VideoPipeline,
    output: &SessionOutput,
    stream: (u32, u32),
    view: (u32, u32),
    fps_cap: u32,
) -> ServerMsg {
    // The scale the client divides stream pixels by to reach the remote's
    // logical space: the output scale times any downscale of the stream.
    let effective_scale = output.scale * stream.0 as f32 / output.width.max(1) as f32;
    // Parameter sets ride in-band on every keyframe, so extradata is empty.
    ServerMsg::StreamConfig {
        codec,
        chroma,
        pipeline: Some(pipeline),
        width: stream.0,
        height: stream.1,
        scale_milli: (effective_scale * 1000.0).round() as u32,
        extradata: Vec::new(),
        aux_extradata: None,
        view_width: view.0,
        view_height: view.1,
        fps_cap,
    }
}

fn encoder_settings(
    width: u32,
    height: u32,
    bitrate: u32,
    fps: u32,
    vbv_ms: u32,
) -> EncoderSettings {
    EncoderSettings {
        width,
        height,
        bitrate,
        framerate: fps,
        vbv_ms,
    }
}

/// Pick the named output, or create a headless one sized to the client.
fn setup_output(
    instance: &hypr_ipc::Instance,
    cfg: &Config,
    caps: &ClientCaps,
) -> Result<SessionOutput> {
    if let Some(name) = &cfg.output {
        let mons = instance.monitors()?;
        let m = if name == "auto" {
            main_monitor(&mons)
        } else {
            mons.iter().find(|m| &m.name == name)
        }
        .with_context(|| format!("no output {name}"))?;
        return Ok(SessionOutput {
            name: m.name.clone(),
            width: if m.transform & 1 != 0 {
                m.height
            } else {
                m.width
            } & !1,
            height: if m.transform & 1 != 0 {
                m.width
            } else {
                m.height
            } & !1,
            scale: m.scale,
            headless: None,
            awake: None,
            _claim: None,
        });
    }
    // Not in the instance's directory: a new file there makes it the newest,
    // which is how a session with no signature picks its compositor.
    let locks = hypr_ipc::runtime_dir()?.join("gliff");
    std::fs::create_dir_all(&locks).context("create the headless name locks' directory")?;
    let (requested, claim) = claim_output_name(&locks, &instance.signature, || {
        instance
            .monitors()
            .map(|mons| mons.into_iter().map(|m| m.name).collect())
    })?;
    let (wait, timed_out) = match instance.create_headless_output(&requested) {
        Ok(()) => (Duration::from_secs(1), None),
        Err(e) if creation_may_complete(&e) => {
            tracing::warn!(error = %e, "headless request timed out; waiting for its named output");
            (Duration::from_secs(10), Some(e))
        }
        Err(e) => return Err(e).context("create headless output"),
    };
    // Own cleanup immediately, including timeouts while polling. Never adopt
    // another session's output or a physical monitor hotplugged during setup.
    let mut output = SessionOutput {
        name: requested,
        width: 0,
        height: 0,
        scale: 1.0,
        headless: Some(instance.clone()),
        awake: None,
        _claim: Some(claim),
    };
    wait_for_output(&output.name, wait, || {
        instance
            .monitors()
            .map(|mons| mons.into_iter().map(|m| m.name).collect())
    })
    .map_err(|e| match timed_out {
        // Report why the output was waited for, not only that it never came.
        Some(cause) => anyhow::Error::new(cause)
            .context("create headless output")
            .context(e),
        None => e,
    })?;
    let width = caps.max_width.clamp(320, 1920) & !1;
    let height = caps.max_height.clamp(240, 1080) & !1;
    if let Err(e) = set_headless_mode(instance, &output.name, width, height, cfg.max_fps, 1.0) {
        tracing::warn!(error = %e, "could not set the headless output mode");
    }
    // Hyprland applies the mode asynchronously; stream whatever it settled
    // on rather than the size we asked for.
    let mut applied = None;
    for _ in 0..10 {
        std::thread::sleep(Duration::from_millis(50));
        let mons = instance.monitors()?;
        let Some(m) = mons.iter().find(|m| m.name == output.name) else {
            continue;
        };
        applied = Some((m.width, m.height, m.scale));
        if m.width == width && m.height == height {
            break;
        }
    }
    let (w, h, scale) = applied.context("headless output vanished")?;
    output.width = w & !1;
    output.height = h & !1;
    output.scale = scale;
    // An output added while the remote sleeps comes up switched off.
    output.awake = Some(KeepAwake::start(instance.clone(), output.name.clone())?);
    Ok(output)
}

/// Request `max_fps` Hz on headless outputs above 60 Hz, falling back to 60 Hz
/// if the compositor refuses the higher refresh rate.
fn set_headless_mode(
    instance: &hypr_ipc::Instance,
    name: &str,
    width: u32,
    height: u32,
    max_fps: u32,
    scale: f32,
) -> Result<()> {
    let want_hz = max_fps.max(60);
    if want_hz > 60 {
        if instance
            .set_monitor_mode(name, width, height, want_hz, scale)
            .is_ok()
        {
            return Ok(());
        }
        tracing::debug!(
            want_hz,
            "compositor refused high refresh rate; falling back to 60 Hz"
        );
    }
    instance
        .set_monitor_mode(name, width, height, 60, scale)
        .map_err(Into::into)
}

/// The lowest `gliff-N` no screen uses and no other session holds. A session
/// started alone always gets the same name, so a monitor rule can name the
/// output, and a desktop that remembers screens by name, such as Omarchy
/// giving each one its own workspaces, sees the same screen come back rather
/// than a new one each time. The lock on `<signature>-gliff-N.lock` holds the
/// name until the session ends, even one that crashes, so a session whose
/// request times out can only ever find its own output.
fn claim_output_name(
    dir: &Path,
    signature: &str,
    mut monitors: impl FnMut() -> hypr_ipc::Result<Vec<String>>,
) -> Result<(String, std::fs::File)> {
    for n in 1..=256 {
        let name = format!("gliff-{n}");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join(format!("{signature}-{name}.lock")))
            .with_context(|| format!("claim headless output name {name}"))?;
        if rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive).is_err() {
            continue;
        }
        // Under the lock, so an output its last holder left behind is listed.
        if !monitors()?.contains(&name) {
            return Ok((name, file));
        }
    }
    anyhow::bail!("no free headless output name")
}

/// A timed-out request may still finish in the compositor. An explicit
/// rejection must fail immediately instead of waiting for an unrelated output.
fn creation_may_complete(error: &hypr_ipc::Error) -> bool {
    matches!(error, hypr_ipc::Error::Io(e)
        if matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock))
}

fn wait_for_output(
    requested: &str,
    wait: Duration,
    mut monitors: impl FnMut() -> hypr_ipc::Result<Vec<String>>,
) -> Result<()> {
    let deadline = Instant::now() + wait;
    loop {
        match monitors() {
            Ok(names) if names.iter().any(|name| name == requested) => return Ok(()),
            Ok(_) => {}
            Err(e) => tracing::debug!(error = %e, "waiting for headless output discovery"),
        }
        let now = Instant::now();
        if now >= deadline {
            anyhow::bail!("headless output {requested} did not appear before the setup deadline");
        }
        std::thread::sleep(Duration::from_millis(200).min(deadline - now));
    }
}

/// The screen the user is most likely looking at: the focused monitor, else
/// the leftmost enabled one.
fn main_monitor(mons: &[hypr_ipc::Monitor]) -> Option<&hypr_ipc::Monitor> {
    let enabled = || mons.iter().filter(|m| !m.disabled);
    enabled()
        .find(|m| m.focused)
        .or_else(|| enabled().min_by_key(|m| (m.x, m.y)))
}

fn capture_config(
    target: &Target,
    output: &str,
    render_node: &std::path::Path,
    capture: CaptureMode,
    allow_shm: bool,
    headless: bool,
) -> CaptureConfig {
    let mut cc = CaptureConfig::new(output.to_string());
    cc.target = target.clone();
    cc.render_node = render_node.to_path_buf();
    cc.shm_fallback = allow_shm;
    cc.mode = capture;
    cc.cursor = true;
    const COMPOSITOR_SLOTS: usize = 2;
    const PENDING_SLOTS: usize = 1;
    const ENCODE_SLOTS: usize = 1;
    const STILL_REFINE_SLOTS: usize = 1;
    cc.buffers = COMPOSITOR_SLOTS + PENDING_SLOTS + ENCODE_SLOTS + STILL_REFINE_SLOTS;
    // The capture thread follows the output's size on its own, so it
    // enforces the headless cap too, in case something other than this
    // session resizes the output.
    if headless {
        cc.max_size = Some(HEADLESS_LIMIT);
    }
    cc
}

fn start_capture(
    target: &Target,
    output: &str,
    render_node: &std::path::Path,
    capture: CaptureMode,
    allow_shm: bool,
    headless: bool,
    tx: UnboundedSender<Incoming>,
) -> Result<Capturer> {
    let cc = capture_config(target, output, render_node, capture, allow_shm, headless);
    let sink = Box::new(move |ev: CaptureEvent| {
        let msg = match ev {
            CaptureEvent::Frame(frame) => Incoming::Frame(frame),
            CaptureEvent::CursorShape {
                width,
                height,
                hot_x,
                hot_y,
                argb,
            } => Incoming::Cursor {
                width,
                height,
                hot_x,
                hot_y,
                argb,
            },
            CaptureEvent::CursorPos { x, y, visible } => Incoming::CursorPos {
                x: x as f64,
                y: y as f64,
                visible,
            },
            CaptureEvent::Stopped => Incoming::Stopped,
            CaptureEvent::Error(e) => Incoming::Error(e),
            CaptureEvent::Ready { .. } => return,
        };
        let _ = tx.send(msg);
    });
    Ok(Capturer::start(cc, sink)?)
}

fn start_input(target: &Target, output: &str, keymap: &str) -> Result<Input> {
    let mut ic = InputConfig::new(output.to_string());
    ic.target = target.clone();
    ic.keymap = (!keymap.is_empty()).then(|| keymap.to_string());
    tracing::debug!(bytes = keymap.len(), "client keymap");
    Ok(Input::start(ic, Box::new(|_| {}))?)
}

/// The largest headless output a client may ask for, whatever its Hello
/// declared. The gliff client asks for at most 3840x2160, which is also the
/// OpenH264 maximum. A larger output is scaled down to the encoder's maximum
/// for the stream anyway, while each capture ring buffer grows with it.
/// 4096 a side is the coded size the VA path assumes when the driver
/// reports no maximum.
const HEADLESS_LIMIT: SizeLimit = SizeLimit {
    side: 4096,
    pixels: 3840 * 2160,
};

/// Fit a requested headless size within the server's limits, keeping the
/// aspect ratio and the sides even. A window too narrow to scale stays at
/// the smallest size resize accepts.
fn headless_cap(width: u32, height: u32) -> (u32, u32) {
    let SizeLimit { side, pixels } = HEADLESS_LIMIT;
    let (w, h) = (f64::from(width), f64::from(height));
    let fit = (f64::from(side) / w)
        .min(f64::from(side) / h)
        .min((pixels as f64 / (w * h)).sqrt())
        .min(1.0);
    let w = ((w * fit) as u32).clamp(320, side);
    let h = ((h * fit) as u32).clamp(240, side);
    (w & !1, h & !1)
}

/// The headless mode to ask Hyprland for: the client's window within the
/// server's cap, rounded so the scale divides it.
fn headless_target(width: u32, height: u32, scale: f32) -> (u32, u32) {
    let (width, height) = headless_cap(width, height);
    hypr_ipc::clean_mode(width, height, scale)
}

fn stream_limit(encoder: (u32, u32), caps: &ClientCaps) -> Result<(u32, u32)> {
    let limit = (
        encoder.0.min(caps.max_width),
        encoder.1.min(caps.max_height),
    );
    anyhow::ensure!(
        limit.0 >= 2 && limit.1 >= 2,
        "client has no usable stream dimensions"
    );
    Ok(limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_setup_failure_after_a_signal_reports_the_host_ending() {
        for (signalled, code) in [(true, ERROR_ENDED_BY_HOST), (false, ERROR_SETUP)] {
            let (socket, peer) = tokio::io::duplex(1024);
            let shutdown = async move {
                if !signalled {
                    std::future::pending::<()>().await;
                }
            };
            let mut writer = Framed::new(socket);
            let step: Result<()> = Err(anyhow::anyhow!("no output"));
            let step = report_setup(&mut writer, std::pin::pin!(shutdown), step).await;
            assert!(step.is_err());
            let msg: ServerMsg = Framed::new(peer).read_msg().await.unwrap();
            assert!(matches!(msg, ServerMsg::Error { code: c, .. } if c == code));
        }
    }
    #[test]
    fn slow_dpms_ipc_does_not_block_the_streaming_runtime() {
        let (started, ready) = std::sync::mpsc::channel();
        let (release, blocked) = std::sync::mpsc::channel();
        let poll = KeepAwake::poll(Duration::from_secs(60), move |_| {
            started.send(()).unwrap();
            blocked.recv().unwrap();
        })
        .unwrap();
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async { tokio::time::sleep(Duration::from_millis(10)).await });
        release.send(()).unwrap();
        drop(poll);
    }

    #[test]
    fn only_the_requested_output_is_adopted() {
        let result = wait_for_output("gliff-42", Duration::ZERO, || {
            Ok(vec!["DP-2".into(), "gliff-420".into(), "gliff-99".into()])
        });
        assert!(result.is_err());
        assert!(
            wait_for_output("gliff-42", Duration::ZERO, || Ok(vec!["gliff-42".into()])).is_ok()
        );
    }

    #[test]
    fn discovery_recovers_after_an_ipc_timeout() {
        let mut calls = 0;
        wait_for_output("gliff-42", Duration::from_millis(500), || {
            calls += 1;
            if calls == 1 {
                Err(hypr_ipc::Error::Io(std::io::ErrorKind::TimedOut.into()))
            } else {
                Ok(vec!["gliff-42".into()])
            }
        })
        .unwrap();
        assert_eq!(calls, 2);
        assert!(creation_may_complete(&hypr_ipc::Error::Io(
            std::io::ErrorKind::WouldBlock.into()
        )));
        assert!(!creation_may_complete(&hypr_ipc::Error::Io(
            std::io::ErrorKind::PermissionDenied.into()
        )));
        assert!(!creation_may_complete(&hypr_ipc::Error::Command {
            command: "output create".into(),
            response: "refused".into()
        }));
    }

    #[test]
    fn each_session_claims_the_lowest_name_no_one_holds() {
        let dir = std::env::temp_dir().join(format!("gliff-claim-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let none = || Ok(Vec::new());
        let (first, held) = claim_output_name(&dir, "sig", || Ok(vec!["eDP-1".into()])).unwrap();
        assert_eq!(first, "gliff-1");
        // Held by a session whose output is not up yet.
        let (second, _second) = claim_output_name(&dir, "sig", none).unwrap();
        assert_eq!(second, "gliff-2");
        // Left behind by a session that crashed: in use, though no one holds it.
        drop(held);
        let (third, _third) =
            claim_output_name(&dir, "sig", || Ok(vec!["gliff-1".into()])).unwrap();
        assert_eq!(third, "gliff-3");
        // Free again once both its output and its session are gone.
        assert_eq!(claim_output_name(&dir, "sig", none).unwrap().0, "gliff-1");
        for n in 1..=3 {
            std::fs::remove_file(dir.join(format!("sig-gliff-{n}.lock"))).unwrap();
        }
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn initial_stream_respects_client_limits_before_first_resize() {
        let caps = ClientCaps {
            max_width: 3840,
            max_height: 2160,
            codecs: vec![Codec::H264],
            chroma: vec![ChromaMode::Single420],
            features: vec![],
        };
        let limit = stream_limit((4096, 4096), &caps).unwrap();
        assert_eq!(EncoderSettings::fit_extent(5120, 1440, limit), (3840, 1080));
        let bad = ClientCaps {
            max_width: 0,
            ..caps
        };
        assert!(stream_limit((4096, 4096), &bad).is_err());
    }

    #[test]
    fn headless_resize_is_capped_by_the_server() {
        // Within the limits: unchanged, apart from even sides.
        assert_eq!(headless_cap(1920, 1080), (1920, 1080));
        assert_eq!(headless_cap(3840, 2160), (3840, 2160));
        assert_eq!(headless_cap(2160, 3840), (2160, 3840));
        assert_eq!(headless_cap(1921, 1081), (1920, 1080));
        // A long side alone is cut to the side limit, the other side with it.
        assert_eq!(headless_cap(8192, 1000), (4096, 500));
        assert_eq!(headless_cap(1000, 8192), (500, 4096));
        assert_eq!(headless_cap(u32::MAX, 1000), (4096, 240));
        assert_eq!(headless_cap(1000, u32::MAX), (320, 4096));
        // Too many pixels: scaled down, keeping the aspect ratio.
        assert_eq!(headless_cap(16384, 16384), (2880, 2880));
        assert_eq!(headless_cap(u32::MAX, u32::MAX), (2880, 2880));
        assert_eq!(headless_cap(4096, 2304), (3840, 2160));
        for (w, h) in [(4096, 4096), (4096, 3000), (3001, 4095), (u32::MAX, 2161)] {
            let (cw, ch) = headless_cap(w, h);
            assert!(cw <= HEADLESS_LIMIT.side && ch <= HEADLESS_LIMIT.side);
            assert!(u64::from(cw) * u64::from(ch) <= HEADLESS_LIMIT.pixels);
            assert!(cw.is_multiple_of(2) && ch.is_multiple_of(2));
            assert!(cw >= 320 && ch >= 240);
        }
    }

    #[test]
    fn served_output_ends_threads_before_the_output() {
        use std::cell::RefCell;
        use std::rc::Rc;

        type Log = Rc<RefCell<Vec<&'static str>>>;
        struct Probe(&'static str, Log);
        impl Drop for Probe {
            fn drop(&mut self) {
                self.1.borrow_mut().push(self.0);
            }
        }
        let served = |log: &Log| ServedOutput {
            output: Probe("output", log.clone()),
            capturer: Some(Probe("capturer", log.clone())),
            input: Some(Probe("input", log.clone())),
        };
        let want = ["capturer", "input", "output"];

        let log = Log::default();
        drop(served(&log));
        assert_eq!(*log.borrow(), want);

        let log = Log::default();
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _served = served(&log);
            panic!("session failed");
        }));
        assert!(unwound.is_err());
        assert_eq!(*log.borrow(), want);
    }

    #[test]
    fn headless_capture_carries_the_size_limit() {
        let config = |headless| {
            capture_config(
                &Target::default(),
                "HEADLESS-2",
                std::path::Path::new("/dev/dri/renderD128"),
                CaptureMode::Auto,
                true,
                headless,
            )
        };
        assert_eq!(config(true).max_size, Some(HEADLESS_LIMIT));
        // A mirrored monitor is the size it is.
        assert_eq!(config(false).max_size, None);
    }

    #[test]
    fn headless_target_applies_the_cap_before_rounding() {
        assert_eq!(headless_target(1920, 1080, 1.0), (1920, 1080));
        assert_eq!(headless_target(1366, 768, 1.25), (1360, 760));
        assert_eq!(headless_target(16384, 16384, 1.0), (2880, 2880));
        assert_eq!(headless_target(u32::MAX, u32::MAX, 1.5), (2880, 2880));
        assert_eq!(headless_target(8192, 4608, 1.25), (3840, 2160));
    }

    #[test]
    fn pace_slot_absorbs_timer_jitter_and_reanchors_after_idle() {
        let interval = Duration::from_secs_f64(1.0 / 60.0);
        let overshoot = Duration::from_millis(1);
        let t0 = Instant::now();
        let mut slot = t0;
        for _ in 0..60 {
            let started = slot + overshoot;
            slot = advance_pace_slot(slot, started, interval);
        }
        let elapsed = slot.duration_since(t0);
        assert!(
            elapsed.abs_diff(Duration::from_secs(1)) < Duration::from_millis(1),
            "60 frames with 1 ms timer overshoot should hold 60 fps, got {elapsed:?}"
        );

        let after_idle = slot + Duration::from_millis(500);
        assert_eq!(
            advance_pace_slot(slot, after_idle, interval),
            after_idle + interval
        );
    }

    #[test]
    fn superseded_in_flight_frames_are_restored_instead_of_freezing() {
        let t0 = Instant::now();
        let all_match = |_: &&str| true;

        let mut q = FrameQueue::new(t0);
        q.on_capture("still");
        let (f, is_refine) = q.take_ready(t0, all_match).unwrap();
        assert!(!is_refine);
        let (_, g0) = q.begin_encode();
        assert_eq!(
            q.on_encoded(f, false, g0, true, false, t0),
            EncodeOutcome::Send
        );

        let t1 = t0 + REFINE_EVERY;
        let (f, is_refine) = q.take_ready(t1, all_match).unwrap();
        assert!(is_refine);
        let (key, g1) = q.begin_encode();
        assert!(!key);
        q.on_reconfigured(t1);
        assert_eq!(
            q.on_encoded(f, true, g1, true, false, t1),
            EncodeOutcome::Superseded
        );
        assert!(q.can_refine());
        let (f2, is_refine2) = q.take_ready(t1, all_match).unwrap();
        assert_eq!(f2, "still");
        assert!(is_refine2);
        let (key2, g2) = q.begin_encode();
        assert!(key2, "post-reconfig frame must be a keyframe");
        assert_eq!(g2, g1 + 1);

        let mut q = FrameQueue::new(t0);
        q.on_capture("newest");
        let (f, _) = q.take_ready(t0, all_match).unwrap();
        let (_, g0) = q.begin_encode();
        q.on_reconfigured(t0);
        assert_eq!(
            q.on_encoded(f, false, g0, true, false, t0),
            EncodeOutcome::Superseded
        );
        let (f2, is_refine2) = q.take_ready(t0, all_match).unwrap();
        assert_eq!(f2, "newest");
        assert!(!is_refine2);
        let (key2, _) = q.begin_encode();
        assert!(key2);

        let mut q = FrameQueue::new(t0);
        q.on_capture("old-size");
        let (f, _) = q.take_ready(t0, all_match).unwrap();
        let (_, g0) = q.begin_encode();
        q.on_reconfigured(t0);
        assert_eq!(
            q.on_encoded(f, false, g0, false, false, t0),
            EncodeOutcome::Superseded
        );
        assert!(q.take_ready(t0, all_match).is_none());
    }

    #[test]
    fn requested_keyframe_fires_immediately_after_final_refine_or_inflight_encode() {
        let t0 = Instant::now();
        let all_match = |_: &&str| true;

        let mut q = FrameQueue::new(t0);
        q.on_capture("still");
        let (f, _) = q.take_ready(t0, all_match).unwrap();
        let (_, g0) = q.begin_encode();
        assert_eq!(
            q.on_encoded(f, false, g0, true, false, t0),
            EncodeOutcome::Send
        );

        let t1 = t0 + REFINE_EVERY;
        let (f, is_refine) = q.take_ready(t1, all_match).unwrap();
        assert!(is_refine);
        let (_, g1) = q.begin_encode();
        q.on_request_keyframe(t1);
        assert_eq!(
            q.on_encoded(f, true, g1, true, true, t1),
            EncodeOutcome::Send
        );
        assert!(
            q.can_refine(),
            "keyframe must remain schedulable after final refine"
        );
        let (kf, is_refine_kf) = q.take_ready(t1, all_match).unwrap();
        assert_eq!(kf, "still");
        assert!(is_refine_kf);
        let (force_key, _) = q.begin_encode();
        assert!(force_key);

        let mut q = FrameQueue::new(t0);
        q.on_capture("frame");
        let (f, _) = q.take_ready(t0, all_match).unwrap();
        let (_, g0) = q.begin_encode();
        q.on_request_keyframe(t0);
        assert_eq!(
            q.on_encoded(f, false, g0, true, false, t0),
            EncodeOutcome::Send
        );
        let (kf, _) = q.take_ready(t0, all_match).unwrap();
        assert_eq!(kf, "frame");
        let (force_key, _) = q.begin_encode();
        assert!(force_key);
    }

    #[test]
    fn encoder_worker_reconfigures_and_preserves_panic_messages() {
        let caps = ClientCaps {
            max_width: 1920,
            max_height: 1080,
            codecs: vec![Codec::H264],
            chroma: vec![ChromaMode::Dual420, ChromaMode::Single420],
            features: vec![],
        };
        let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
        let (mut worker, ready) = EncoderWorker::start(
            WorkerStart {
                video_mode: VideoMode::Cpu,
                capture_mode: CaptureMode::Shm,
                render_node: PathBuf::from("/dev/null"),
                low_bandwidth: false,
                full_chroma: false,
                bitrate: None,
                max_fps: 60,
                caps,
                output_size: (640, 360),
                start_fps: 30,
            },
            ev_tx,
        )
        .unwrap();
        assert_eq!(ready.pipeline, VideoPipeline::Cpu);
        assert_eq!(ready.stream, (640, 360));

        worker.set_rate(4_000_000, 60, 250);
        let ok_settings = encoder_settings(320, 180, 2_000_000, 30, 250);
        worker.reconfigure(ok_settings, false).unwrap();
        let bad_settings = encoder_settings(321, 180, 2_000_000, 30, 250);
        assert!(worker.reconfigure(bad_settings, false).is_err());
        let dual_settings = encoder_settings(320, 180, 2_000_000, 30, 250);
        worker.fall_back_to_cpu(dual_settings, true).unwrap();
        drop(worker);

        let (tx, _rx) = std::sync::mpsc::channel();
        let join = std::thread::spawn(|| panic!("boom from encoder"));
        let mut panicked = EncoderWorker {
            tx,
            join: Some(join),
        };
        let err = panicked.join_error("encoder worker thread ended");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("boom from encoder"),
            "expected panic message in {msg:?}"
        );
    }
}
