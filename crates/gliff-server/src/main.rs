//! gliff-server: captures a Hyprland output, encodes it as Dual420 4:4:4, and
//! serves it to one client over the gliff protocol. `--stdio` (spawned by ssh)
//! or `--listen` (dev, localhost).

#![forbid(unsafe_code)]

mod clipboard;
mod notify;
mod rate;
mod session;
mod writer;

use std::future::Future;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Parser;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpListener;
use tokio::signal::unix::{signal, SignalKind};

use hypr_wl::Target;

#[derive(Parser)]
#[command(
    name = "gliff-server",
    version,
    about = "Serve a Hyprland session over the gliff protocol"
)]
struct Cli {
    /// Serve over stdin/stdout (spawned by ssh). stdout carries the protocol.
    #[arg(long, conflicts_with = "listen")]
    stdio: bool,
    /// Dev only: listen on a TCP address (no auth; localhost).
    #[arg(long)]
    listen: Option<String>,
    /// Allow an unauthenticated development listener on non-loopback addresses.
    #[arg(long, requires = "listen")]
    allow_remote: bool,
    /// Mirror an existing output: a name like `DP-1`, or `auto` for the
    /// focused one (the default).
    #[arg(long, conflicts_with = "headless")]
    output: Option<String>,
    /// Create a dedicated headless output sized and scaled to the client
    /// window instead of mirroring.
    #[arg(long)]
    headless: bool,
    /// Hyprland instance signature (default: newest).
    #[arg(long)]
    instance: Option<String>,
    /// DRM render node for Vulkan and GBM.
    #[arg(long)]
    render_node: Option<PathBuf>,
    /// Single 4:2:0 stream instead of 4:4:4 (lower bandwidth).
    #[arg(long)]
    low_bandwidth: bool,
    /// Maximum bitrate in bits per second (default: derived from size). The
    /// server adapts below it when the link shows queueing.
    #[arg(long)]
    bitrate: Option<u32>,
    /// Video pipeline: `gpu` (Vulkan compute + VA-API, falling back to the
    /// CPU when unavailable) or `cpu` (force OpenH264 on the CPU). Overrides
    /// the GLIFF_VIDEO environment variable.
    #[arg(long, value_parser = ["gpu", "cpu"])]
    video: Option<String>,
    /// Keep dual-stream 4:4:4 colour on the CPU pipeline, which defaults to
    /// a single 4:2:0 stream to halve the encode work.
    #[arg(long)]
    full_chroma: bool,
    /// Capture buffers: `auto` (dmabufs, falling back to wl_shm when the
    /// compositor offers no dmabuf or the render node cannot allocate),
    /// `dmabuf` (never wl_shm) or `shm` (the compositor reads each frame back
    /// into wl_shm; for a dmabuf that allocates but is never filled, such as
    /// a VM's virtio-gpu, and takes the CPU video pipeline). Overrides the
    /// GLIFF_CAPTURE environment variable.
    #[arg(long, value_parser = ["auto", "dmabuf", "shm"])]
    capture: Option<String>,
    /// Maximum frame rate the server will drive (5 to 240, default 60).
    /// Overrides the GLIFF_MAX_FPS environment variable.
    #[arg(long, value_parser = clap::value_parser!(u32).range(5..=240))]
    max_fps: Option<u32>,
}

const DEFAULT_MAX_FPS: u32 = 60;
const MIN_MAX_FPS: u32 = 5;
const MAX_MAX_FPS: u32 = 240;

fn resolve_max_fps(cli: Option<u32>, env: Option<&str>) -> u32 {
    if let Some(fps) = cli {
        return fps;
    }
    if let Some(raw) = env {
        match raw.trim().parse::<u32>() {
            Ok(fps) if (MIN_MAX_FPS..=MAX_MAX_FPS).contains(&fps) => return fps,
            _ => tracing::warn!(
                value = raw,
                "GLIFF_MAX_FPS must be an integer between {MIN_MAX_FPS} and {MAX_MAX_FPS}; ignoring"
            ),
        }
    }
    DEFAULT_MAX_FPS
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // In --stdio mode stdout IS the protocol: all logs go to stderr.
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    if cli.stdio {
        assert_stdout_is_free()?;
    }

    let target = Target {
        display: None,
        instance: cli.instance.clone(),
    };
    let render_node = hypr_capture::render_node_for_target(cli.render_node.as_deref(), &target);
    let cfg = session::Config {
        target,
        output: if cli.headless {
            None
        } else {
            Some(cli.output.clone().unwrap_or_else(|| "auto".into()))
        },
        render_node,
        low_bandwidth: cli.low_bandwidth,
        bitrate: cli.bitrate,
        video: gliff_sw::VideoMode::resolve(cli.video.as_deref()),
        full_chroma: cli.full_chroma,
        capture: hypr_capture::CaptureMode::resolve(cli.capture.as_deref()),
        max_fps: resolve_max_fps(cli.max_fps, std::env::var("GLIFF_MAX_FPS").ok().as_deref()),
    };

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let local = tokio::task::LocalSet::new();
    let result = local.block_on(&rt, async move {
        if let Some(addr) = cli.listen {
            let addresses: Vec<_> = tokio::net::lookup_host(&addr).await?.collect();
            validate_listen_addresses(&addresses, cli.allow_remote)?;
            let listener = TcpListener::bind(addresses.as_slice())
                .await
                .with_context(|| format!("bind {addr}"))?;
            tracing::info!(%addr, "listening (dev mode, no auth)");
            let (stream, peer) = listener.accept().await?;
            tracing::info!(%peer, "client connected");
            stream.set_nodelay(true)?;
            let (rd, wr) = tokio::io::split(stream);
            serve(rd, wr, cfg).await
        } else {
            let rd = tokio::io::stdin();
            let wr = tokio::io::stdout();
            serve(rd, wr, cfg).await
        }
    });
    drop(local);
    // The stdin read blocks a thread that cannot be cancelled, so dropping
    // the runtime would wait until the client closes the pipe.
    rt.shutdown_timeout(Duration::from_millis(100));
    result
}

async fn serve<R, W>(rd: R, wr: W, cfg: session::Config) -> Result<()>
where
    R: AsyncRead + Unpin + 'static,
    W: AsyncWrite + Unpin + 'static,
{
    let shutdown = shutdown_signal().context("listen for SIGTERM and SIGINT")?;
    match session::run(rd, wr, cfg, shutdown).await {
        Ok(()) => Ok(()),
        Err(e) => {
            tracing::error!(error = %e, "session ended with error");
            Err(e)
        }
    }
}

/// Resolves on the first SIGTERM or SIGINT. The handlers are installed here,
/// so a signal that arrives while the session is still setting up is kept,
/// and they replace the default exit for the rest of the process.
fn shutdown_signal() -> std::io::Result<impl Future<Output = ()>> {
    let mut terminate = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    Ok(async move {
        tokio::select! {
            _ = terminate.recv() => {}
            _ = interrupt.recv() => {}
        }
    })
}

/// In --stdio mode nothing else may hold fd 1, or it would corrupt the wire.
fn assert_stdout_is_free() -> Result<()> {
    // A best-effort check: stdout must be a pipe or socket, not a tty.
    use std::io::IsTerminal;
    if std::io::stdout().is_terminal() {
        anyhow::bail!("--stdio requires stdout to be a pipe (it is a terminal)");
    }
    Ok(())
}

fn validate_listen_addresses(addresses: &[std::net::SocketAddr], allow_remote: bool) -> Result<()> {
    anyhow::ensure!(
        !addresses.is_empty(),
        "listen address resolved to no addresses"
    );
    anyhow::ensure!(allow_remote || addresses.iter().all(|a| a.ip().is_loopback()),
        "unauthenticated --listen requires a loopback address; use --allow-remote to expose the desktop to the network");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn development_listener_requires_loopback_or_explicit_opt_in() {
        for addr in ["0.0.0.0:9000", "[::]:9000", "192.168.1.2:9000"] {
            let addresses = [addr.parse().unwrap()];
            assert!(validate_listen_addresses(&addresses, false).is_err());
            assert!(validate_listen_addresses(&addresses, true).is_ok());
        }
        let local = [
            "127.0.0.1:9000".parse().unwrap(),
            "[::1]:9000".parse().unwrap(),
        ];
        assert!(validate_listen_addresses(&local, false).is_ok());
        assert!(
            validate_listen_addresses(&[local[0], "0.0.0.0:9000".parse().unwrap()], false).is_err()
        );
        assert!(validate_listen_addresses(&[], false).is_err());
    }

    #[test]
    fn resolve_max_fps_defaults_to_60_and_ignores_invalid_env() {
        assert_eq!(resolve_max_fps(None, None), 60);
        assert_eq!(resolve_max_fps(Some(120), Some("90")), 120);
        assert_eq!(resolve_max_fps(None, Some("144")), 144);
        assert_eq!(resolve_max_fps(None, Some("240")), 240);
        assert_eq!(resolve_max_fps(None, Some("")), 60);
        assert_eq!(resolve_max_fps(None, Some("fast")), 60);
        assert_eq!(resolve_max_fps(None, Some("4")), 60);
        assert_eq!(resolve_max_fps(None, Some("241")), 60);
    }

    #[test]
    fn cli_max_fps_validates_range() {
        let ok = Cli::try_parse_from(["gliff-server", "--max-fps", "240"]).unwrap();
        assert_eq!(ok.max_fps, Some(240));
        assert!(Cli::try_parse_from(["gliff-server", "--max-fps", "4"]).is_err());
        assert!(Cli::try_parse_from(["gliff-server", "--max-fps", "241"]).is_err());
    }
}
