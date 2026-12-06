//! Clipboard bridge via `ext-data-control-v1`, on its own thread and Wayland
//! connection. It moves no data itself: it reports which mime types the
//! compositor's selection offers and hands out a pipe to read one of them; in
//! the other direction it advertises a set of mime types on behalf of the
//! remote and hands the owner the pipe of every application that pastes.
//! Every source we set carries [`OWN_SOURCE_MIME`], so a selection of ours is
//! never reported back as new and never read back into itself.

use std::collections::{HashMap, VecDeque};
use std::os::fd::{AsFd, OwnedFd};
use std::sync::mpsc;
use std::time::Duration;

use calloop::channel::{self, Sender};
use nix::fcntl::OFlag;
use nix::unistd::pipe2;
use wayland_client::globals::GlobalListContents;
use wayland_client::protocol::wl_callback::{self, WlCallback};
use wayland_client::protocol::wl_registry::WlRegistry;
use wayland_client::protocol::wl_seat::{self, WlSeat};
use wayland_client::{delegate_noop, Connection, Dispatch, QueueHandle};
use wayland_protocols::ext::data_control::v1::client::ext_data_control_device_v1::{
    self as device, ExtDataControlDeviceV1,
};
use wayland_protocols::ext::data_control::v1::client::ext_data_control_manager_v1::ExtDataControlManagerV1;
use wayland_protocols::ext::data_control::v1::client::ext_data_control_offer_v1::{
    self as offer, ExtDataControlOfferV1,
};
use wayland_protocols::ext::data_control::v1::client::ext_data_control_source_v1::{
    self as source, ExtDataControlSourceV1,
};

use crate::{Error, Result};
use hypr_wl::{LoopState, Outputs, Seat, Target};

/// Marks a selection as set by [`Clipboard::offer`]. It carries no data. A
/// clipboard manager that republishes our selection keeps the marker, so its
/// copy of the remote's item is not reported as new either.
pub const OWN_SOURCE_MIME: &str = "application/x-hypr-input-source";

#[derive(Debug)]
pub enum ClipboardEvent {
    /// The compositor's selection changed and offers these mime types (empty
    /// when it was cleared). Read one with [`Clipboard::receive`].
    Selection {
        generation: u64,
        mime_types: Vec<String>,
    },
    /// An application pastes from the selection set with [`Clipboard::offer`]:
    /// write the item in `mime_type` to `fd` and close it.
    Paste { mime_type: String, fd: OwnedFd },
}

pub type ClipboardSink = Box<dyn FnMut(ClipboardEvent) + Send>;

struct Offer {
    mime_types: Vec<String>,
    seen: Option<u32>,
    installed: Option<mpsc::SyncSender<bool>>,
}

enum Cmd {
    Offer(Offer),
    Receive {
        mime_type: String,
        reply: mpsc::Sender<Result<OwnedFd>>,
    },
    Stop,
}

/// Handle to the clipboard thread.
pub struct Clipboard {
    cmd: Sender<Cmd>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl Clipboard {
    pub fn start(target: Target, sink: ClipboardSink) -> Result<Self> {
        let (ready_tx, ready_rx) = mpsc::channel();
        let (cmd, join) = spawn(target, sink, ready_tx)?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                cmd,
                join: Some(join),
            }),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(Error::Input("clipboard thread gone".into())),
        }
    }

    /// Become the compositor's selection, offering `mime_types`; each paste
    /// arrives as [`ClipboardEvent::Paste`]. An empty list withdraws our
    /// selection if we still hold it.
    pub fn offer(&self, mime_types: Vec<String>) {
        let _ = self.cmd.send(Cmd::Offer(Offer {
            mime_types,
            seen: None,
            installed: None,
        }));
    }

    /// Check the host generation and replace its selection on the same thread.
    pub fn offer_if_current(&self, mime_types: Vec<String>, seen: Option<u32>) -> bool {
        let (tx, rx) = mpsc::sync_channel(0);
        self.cmd
            .send(Cmd::Offer(Offer {
                mime_types,
                seen,
                installed: Some(tx),
            }))
            .is_ok()
            && rx.recv_timeout(Duration::from_secs(2)).unwrap_or(false)
    }

    /// Ask the current selection's owner for `mime_type`; the returned pipe
    /// yields the bytes and then EOF.
    pub fn receive(&self, mime_type: String) -> Result<OwnedFd> {
        let (reply, rx) = mpsc::channel();
        self.cmd
            .send(Cmd::Receive { mime_type, reply })
            .map_err(|_| Error::ThreadGone)?;
        rx.recv_timeout(Duration::from_secs(2))
            .map_err(|_| Error::ThreadGone)?
    }
}

impl Drop for Clipboard {
    fn drop(&mut self) {
        let _ = self.cmd.send(Cmd::Stop);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

struct State {
    sink: ClipboardSink,
    conn: Connection,
    qh: QueueHandle<State>,
    seat: Seat,
    outputs: Outputs,
    manager: ExtDataControlManagerV1,
    device: Option<ExtDataControlDeviceV1>,
    /// mimes advertised by each live incoming offer.
    offers: HashMap<ExtDataControlOfferV1, Vec<String>>,
    /// the selection's current offer, kept until the selection changes.
    current: Option<ExtDataControlOfferV1>,
    our_source: Option<ExtDataControlSourceV1>,
    echo: EchoGuard,
    selection: HostSelection,
    pending_set: bool,
    offers_to_install: VecDeque<Offer>,
    deferred_selection: Option<Vec<String>>,
    quit: bool,
}

fn spawn(
    target: Target,
    sink: ClipboardSink,
    ready_tx: mpsc::Sender<Result<()>>,
) -> Result<(Sender<Cmd>, std::thread::JoinHandle<()>)> {
    let (tx, rx) = channel::channel::<Cmd>();
    let join = std::thread::Builder::new()
        .name("hypr-clip".into())
        .spawn(move || {
            let mut sink = sink;
            if let Err(e) = run(target, &mut sink, rx, ready_tx.clone()) {
                let _ = ready_tx.send(Err(Error::Input(e.to_string())));
            }
        })?;
    Ok((tx, join))
}

fn run(
    target: Target,
    sink: &mut ClipboardSink,
    rx: channel::Channel<Cmd>,
    ready_tx: mpsc::Sender<Result<()>>,
) -> Result<()> {
    let (conn, globals, mut queue) = hypr_wl::init::<State>(&target)?;
    let qh = queue.handle();
    let manager: ExtDataControlManagerV1 = globals
        .bind(&qh, 1..=1, ())
        .map_err(|_| hypr_wl::Error::MissingGlobal("ext_data_control_manager_v1"))?;
    let outputs = Outputs::bind(&globals, &qh)?;
    let seat = Seat::bind(&globals, &qh)?;

    let mut state = State {
        sink: Box::new(|_| {}),
        conn: conn.clone(),
        qh: qh.clone(),
        seat,
        outputs,
        manager,
        device: None,
        offers: HashMap::new(),
        current: None,
        our_source: None,
        echo: EchoGuard::default(),
        selection: HostSelection::default(),
        pending_set: false,
        offers_to_install: VecDeque::new(),
        deferred_selection: None,
        quit: false,
    };
    std::mem::swap(&mut state.sink, sink);
    queue.roundtrip(&mut state)?;

    let seat = state.seat.wl_seat()?.clone();
    let device = state.manager.get_data_device(&seat, &qh, ());
    state.device = Some(device);
    let _ = ready_tx.send(Ok(()));

    let result = hypr_wl::run_loop(conn, queue, rx, &mut state);
    std::mem::swap(&mut state.sink, sink);
    Ok(result?)
}

impl LoopState for State {
    type Cmd = Cmd;

    fn on_cmd(&mut self, cmd: Cmd) {
        match cmd {
            Cmd::Offer(offer) => {
                self.offers_to_install.push_back(offer);
                self.install_offers();
            }
            Cmd::Receive { mime_type, reply } => {
                let _ = reply.send(self.receive(&mime_type));
            }
            Cmd::Stop => self.stop(),
        }
        let _ = self.conn.flush();
    }

    fn stop(&mut self) {
        self.quit = true;
    }

    fn stop_requested(&self) -> bool {
        self.quit
    }
}

impl State {
    // Once the compositor confirms our last set, we know whether a host
    // selection observed during the roundtrip survived or was our set's echo.
    fn install_offers(&mut self) {
        while !self.pending_set {
            let Some(offer) = self.offers_to_install.pop_front() else {
                break;
            };
            let accepted = self.selection.accepts(offer.seen);
            // Commit only if the caller is still waiting. The zero-capacity
            // reply channel cannot acknowledge an offer after it times out.
            if let Some(reply) = offer.installed {
                if reply.send(accepted).is_err() {
                    continue;
                }
            }
            if accepted {
                if offer.mime_types.is_empty() {
                    self.withdraw();
                } else {
                    self.set_selection(offer.mime_types);
                }
            }
        }
    }

    fn set_selection(&mut self, mimes: Vec<String>) {
        let src = self.manager.create_data_source(&self.qh, ());
        for m in &mimes {
            src.offer(m.clone());
        }
        src.offer(OWN_SOURCE_MIME.to_string());
        if let Some(device) = &self.device {
            device.set_selection(Some(&src));
            // A host change already in the Wayland socket may precede our
            // replacement. Publish only the selection that survives the sync.
            self.pending_set = true;
            self.conn.display().sync(&self.qh, SelectionSet);
        }
        // The old source goes only once it is replaced: destroying the
        // current selection's source clears the selection first.
        if let Some(old) = self.our_source.replace(src) {
            old.destroy();
        }
    }

    fn withdraw(&mut self) {
        if let Some(old) = self.our_source.take() {
            if let Some(device) = &self.device {
                device.set_selection(None);
            }
            old.destroy();
            let withdrawal = self.echo.withdrawn();
            self.conn.display().sync(&self.qh, withdrawal);
        }
    }

    fn receive(&mut self, mime: &str) -> Result<OwnedFd> {
        let off = self
            .current
            .as_ref()
            .ok_or_else(|| Error::Input("no selection".into()))?;
        let mimes = self.offers.get(off).map(Vec::as_slice).unwrap_or_default();
        if is_own_selection(mimes) {
            return Err(Error::Input("selection is our own".into()));
        }
        if !mimes.iter().any(|a| a == mime) {
            return Err(Error::Input(format!("selection has no {mime}")));
        }
        let (read_fd, write_fd) =
            pipe2(OFlag::O_CLOEXEC).map_err(|e| Error::Input(e.to_string()))?;
        off.receive(mime.to_string(), write_fd.as_fd());
        drop(write_fd);
        let _ = self.conn.flush();
        Ok(read_fd)
    }

    fn on_selection(&mut self, id: Option<ExtDataControlOfferV1>) {
        // Every offer but the new selection's is stale; destroy them so offer
        // proxies and map entries do not accumulate.
        let stale: Vec<_> = self
            .offers
            .keys()
            .filter(|o| Some(*o) != id.as_ref())
            .cloned()
            .collect();
        for off in stale {
            self.offers.remove(&off);
            off.destroy();
        }
        self.current = id.clone();
        let mimes = id
            .as_ref()
            .and_then(|o| self.offers.get(o))
            .cloned()
            .unwrap_or_default();
        self.selection_changed(mimes);
    }

    fn selection_changed(&mut self, mimes: Vec<String>) {
        if self.echo.is_echo(&mimes) {
            self.deferred_selection = None;
        } else if self.pending_set {
            self.deferred_selection = Some(mimes);
        } else {
            self.publish_selection(mimes);
        }
    }

    fn publish_selection(&mut self, mime_types: Vec<String>) {
        self.selection.changed(mime_types.is_empty());
        (self.sink)(ClipboardEvent::Selection {
            generation: self.selection.generation,
            mime_types,
        });
    }

    fn clear_offers(&mut self) {
        for (off, _) in self.offers.drain() {
            off.destroy();
        }
        self.current = None;
    }
}

#[derive(Default)]
struct HostSelection {
    generation: u64,
    has_data: bool,
}

impl HostSelection {
    fn changed(&mut self, empty: bool) {
        self.generation = self.generation.wrapping_add(1);
        self.has_data = !empty;
    }

    fn accepts(&self, seen: Option<u32>) -> bool {
        !self.has_data || seen.is_none_or(|serial| serial == self.generation as u32)
    }
}

struct SelectionSet;

impl Dispatch<WlCallback, SelectionSet> for State {
    fn event(
        s: &mut Self,
        _: &WlCallback,
        event: wl_callback::Event,
        _: &SelectionSet,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_callback::Event::Done { .. } = event {
            s.pending_set = false;
            if let Some(mimes) = s.deferred_selection.take() {
                s.publish_selection(mimes);
            }
            s.install_offers();
        }
    }
}

fn is_own_selection(mimes: &[String]) -> bool {
    mimes.iter().any(|m| m == OWN_SOURCE_MIME)
}

/// Tells the compositor's reports of our own changes from changes made by
/// others: our source comes back as a selection that lists our marker, and
/// a withdrawal as one empty selection. A withdrawal of a selection that was
/// already cleared has no echo, so each one expires at the display sync that
/// follows it.
#[derive(Default)]
struct EchoGuard {
    withdrawn: u64,
    settled: u64,
}

impl EchoGuard {
    fn withdrawn(&mut self) -> u64 {
        self.withdrawn += 1;
        self.withdrawn
    }

    fn settle(&mut self, withdrawal: u64) {
        self.settled = self.settled.max(withdrawal);
    }

    fn is_echo(&mut self, mimes: &[String]) -> bool {
        if !mimes.is_empty() {
            return is_own_selection(mimes);
        }
        let pending = self.settled < self.withdrawn;
        if pending {
            self.settled += 1;
        }
        pending
    }
}

impl Dispatch<WlCallback, u64> for State {
    fn event(
        s: &mut Self,
        _: &WlCallback,
        e: wl_callback::Event,
        withdrawal: &u64,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_callback::Event::Done { .. } = e {
            s.echo.settle(*withdrawal);
        }
    }
}

impl Dispatch<WlRegistry, GlobalListContents> for State {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: wayland_client::protocol::wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlSeat, ()> for State {
    fn event(
        s: &mut Self,
        _: &WlSeat,
        e: wl_seat::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        s.seat.handle(e);
    }
}

impl Dispatch<wayland_client::protocol::wl_output::WlOutput, ()> for State {
    fn event(
        s: &mut Self,
        o: &wayland_client::protocol::wl_output::WlOutput,
        e: wayland_client::protocol::wl_output::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        s.outputs.handle(o, e);
    }
}

impl Dispatch<ExtDataControlDeviceV1, ()> for State {
    fn event(
        s: &mut Self,
        _: &ExtDataControlDeviceV1,
        e: device::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match e {
            device::Event::DataOffer { id } => {
                s.offers.insert(id, Vec::new());
            }
            device::Event::Selection { id } => s.on_selection(id),
            device::Event::Finished => {
                s.clear_offers();
                s.quit = true;
            }
            _ => {}
        }
    }

    wayland_client::event_created_child!(State, ExtDataControlDeviceV1, [
        device::EVT_DATA_OFFER_OPCODE => (ExtDataControlOfferV1, ()),
    ]);
}

impl Dispatch<ExtDataControlOfferV1, ()> for State {
    fn event(
        s: &mut Self,
        off: &ExtDataControlOfferV1,
        e: offer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let offer::Event::Offer { mime_type } = e {
            s.offers.entry(off.clone()).or_default().push(mime_type);
        }
    }
}

impl Dispatch<ExtDataControlSourceV1, ()> for State {
    fn event(
        s: &mut Self,
        src: &ExtDataControlSourceV1,
        e: source::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let ours = s.our_source.as_ref() == Some(src);
        match e {
            source::Event::Send { mime_type, fd } if ours => {
                if mime_type != OWN_SOURCE_MIME {
                    (s.sink)(ClipboardEvent::Paste { mime_type, fd });
                }
            }
            source::Event::Cancelled if ours => {
                s.our_source = None;
            }
            _ => {}
        }
    }
}

delegate_noop!(State: ExtDataControlManagerV1);

#[cfg(test)]
mod tests {
    use super::{EchoGuard, OWN_SOURCE_MIME};

    #[test]
    fn a_host_change_waiting_in_the_bridge_queue_already_owns_the_selection() {
        let mut host = super::HostSelection::default();
        let last_delivered = host.generation as u32;
        host.changed(false);
        assert!(!host.accepts(Some(last_delivered)));
        assert!(host.accepts(Some(host.generation as u32)));
        assert!(host.accepts(None));
        host.changed(true);
        assert!(host.accepts(Some(last_delivered)));
    }

    #[test]
    fn client_copy_during_set_sync_uses_the_surviving_selection() {
        use super::*;
        use std::os::unix::net::UnixStream;

        struct Registry;
        delegate_noop!(Registry: WlRegistry);
        let (socket, _peer) = UnixStream::pair().unwrap();
        let conn = Connection::from_socket(socket).unwrap();
        let registry_queue = conn.new_event_queue::<Registry>();
        let registry = conn.display().get_registry(&registry_queue.handle(), ());
        let queue = conn.new_event_queue::<State>();
        let qh = queue.handle();
        let manager: ExtDataControlManagerV1 = registry.bind(1, 1, &qh, ());
        let seat: WlSeat = registry.bind(2, 1, &qh, ());
        let device = manager.get_data_device(&seat, &qh, ());
        let mut state = State {
            sink: Box::new(|_| {}),
            conn: conn.clone(),
            qh: qh.clone(),
            seat: Seat::default(),
            outputs: Outputs::default(),
            manager,
            device: Some(device),
            offers: HashMap::new(),
            current: None,
            our_source: None,
            echo: EchoGuard::default(),
            selection: HostSelection::default(),
            pending_set: false,
            offers_to_install: VecDeque::new(),
            deferred_selection: None,
            quit: false,
        };
        // The caller timed out before this command reached the clipboard thread.
        let (installed, answer) = mpsc::sync_channel(0);
        drop(answer);
        state.on_cmd(Cmd::Offer(Offer {
            mime_types: mimes(&["text/plain"]),
            seen: Some(0),
            installed: Some(installed),
        }));
        assert!(state.our_source.is_none());

        for superseded in [false, true] {
            let seen = Some(state.selection.generation as u32);
            state.set_selection(mimes(&["text/plain"]));
            state.selection_changed(mimes(&["image/png"]));
            let (installed, answer) = mpsc::sync_channel(1);
            state.on_cmd(Cmd::Offer(Offer {
                mime_types: mimes(&["text/plain"]),
                seen,
                installed: Some(installed),
            }));
            assert!(matches!(answer.try_recv(), Err(mpsc::TryRecvError::Empty)));
            if superseded {
                state.selection_changed(mimes(&[OWN_SOURCE_MIME]));
            }
            let callback = conn.display().sync(&qh, SelectionSet);
            <State as Dispatch<WlCallback, SelectionSet>>::event(
                &mut state,
                &callback,
                wl_callback::Event::Done { callback_data: 0 },
                &SelectionSet,
                &conn,
                &qh,
            );
            assert_eq!(answer.try_recv().unwrap(), superseded);
        }
    }

    fn mimes(list: &[&str]) -> Vec<String> {
        list.iter().map(|m| m.to_string()).collect()
    }

    #[test]
    fn a_selection_with_our_marker_is_an_echo() {
        let mut guard = EchoGuard::default();
        let ours = mimes(&["image/png", OWN_SOURCE_MIME]);
        assert!(guard.is_echo(&ours));
        assert!(guard.is_echo(&ours));
    }

    #[test]
    fn a_selection_without_our_marker_is_new() {
        let mut guard = EchoGuard::default();
        assert!(!guard.is_echo(&mimes(&["image/png"])));
    }

    #[test]
    fn an_empty_selection_is_an_echo_only_after_a_withdrawal() {
        let mut guard = EchoGuard::default();
        assert!(!guard.is_echo(&[]));
        guard.withdrawn();
        assert!(guard.is_echo(&[]));
        assert!(!guard.is_echo(&[]));
    }

    #[test]
    fn a_withdrawal_queued_behind_our_selection_is_still_an_echo() {
        let mut guard = EchoGuard::default();
        guard.withdrawn();
        assert!(guard.is_echo(&mimes(&["text/plain", OWN_SOURCE_MIME])));
        assert!(guard.is_echo(&[]));
    }

    #[test]
    fn a_withdrawal_without_an_echo_expires_at_its_sync() {
        let mut guard = EchoGuard::default();
        let withdrawal = guard.withdrawn();
        guard.settle(withdrawal);
        assert!(!guard.is_echo(&[]));
    }

    #[test]
    fn a_sync_after_the_echo_leaves_a_later_withdrawal_pending() {
        let mut guard = EchoGuard::default();
        let first = guard.withdrawn();
        assert!(guard.is_echo(&[]));
        guard.withdrawn();
        guard.settle(first);
        assert!(guard.is_echo(&[]));
        assert!(!guard.is_echo(&[]));
    }

    #[test]
    fn a_new_selection_does_not_spend_a_pending_withdrawal() {
        let mut guard = EchoGuard::default();
        guard.withdrawn();
        assert!(!guard.is_echo(&mimes(&["text/plain"])));
        assert!(guard.is_echo(&[]));
    }
}
