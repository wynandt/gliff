//! Joins the compositor's clipboard (`hypr_input::Clipboard`) to the peer
//! (`gliff_transport::clipboard::Transfers`).
//!
//! Compositor to client: a new selection becomes an Offer of its mime types
//! (a `text/uri-list` is read and turned into a file list); when the client
//! asks for an item, the compositor's pipe for it is streamed out.
//!
//! Client to compositor: the client's Offer is advertised as our selection;
//! when an application pastes, the item is fetched from the client straight
//! into the application's pipe. A file paste first spools every file, once
//! per offer, then hands the application a URI list pointing at the spool.

use std::cell::{Cell, RefCell};
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Duration;

use bytes::Bytes;
use tokio::io::AsyncReadExt;
use tokio::net::unix::pipe;
use tokio::sync::OnceCell;

use gliff_proto::clipboard::{
    file_list_body, forwardable_mimes, is_file_mime, is_sensitive, local_mimes_for_offer,
    parse_uri_list, resolve_mime, MAX_ITEM,
};
use gliff_proto::{ClipboardFile, ClipboardItem, ClipboardMsg};
use gliff_transport::clipboard::files::{
    fetch_files, list_files, open_source, retire, write_body, LocalFiles, Spool,
};
use gliff_transport::clipboard::progress::{describe_files, describe_mime, Jobs};
use gliff_transport::clipboard::{Event, PipeSink, ReadSource, Transfers, WriteSink};
use hypr_input::{Clipboard, ClipboardEvent};

/// Longest `text/uri-list` we read to build an offer.
const URI_LIST_MAX: usize = 1024 * 1024;

#[derive(Default)]
struct LocalOffer {
    /// Serial of the offer this selection was (or will be) sent as; a
    /// request against a replaced offer is refused. None while the client's
    /// offer holds the selection, or before the first selection.
    serial: Option<u32>,
    /// Mime types the compositor's current selection advertises, or none
    /// when it is not to be read.
    mime_types: Vec<String>,
    files: LocalFiles,
}

#[derive(Default)]
struct RemoteOffer {
    serial: u32,
    files: Vec<ClipboardFile>,
    /// The files once spooled for a paste; filled at most once per offer.
    spooled: Rc<OnceCell<Vec<PathBuf>>>,
    spool: Option<Rc<Spool>>,
}

pub struct Bridge {
    transfers: Transfers,
    jobs: Jobs,
    compositor: Option<Clipboard>,
    local: Rc<RefCell<LocalOffer>>,
    remote: Rc<RefCell<RemoteOffer>>,
    /// Bumped per selection so a slow offer build for a stale one is dropped.
    selection_gen: Rc<Cell<u64>>,
}

impl Bridge {
    pub fn new(transfers: Transfers, jobs: Jobs, compositor: Option<Clipboard>) -> Self {
        Self {
            transfers,
            jobs,
            compositor,
            local: Rc::default(),
            remote: Rc::default(),
            selection_gen: Rc::new(Cell::new(0)),
        }
    }

    /// A message from the client.
    pub fn on_peer_msg(&self, msg: ClipboardMsg, payload: Bytes) {
        match self.transfers.on_msg(msg, payload) {
            Some(Event::Offer {
                serial,
                mime_types,
                files,
            }) => self.on_remote_offer(serial, mime_types, files),
            Some(Event::Request { id, serial, item }) => self.on_request(id, serial, item),
            None => {}
        }
    }

    /// An event from the compositor's clipboard thread.
    pub fn on_compositor_event(&self, ev: ClipboardEvent) {
        match ev {
            ClipboardEvent::Selection { mime_types } => self.on_selection(mime_types),
            ClipboardEvent::Paste {
                mime_type,
                fd,
                serial,
            } => self.on_paste(mime_type, fd, serial),
        }
    }

    fn on_remote_offer(&self, serial: u32, mime_types: Vec<String>, files: Vec<ClipboardFile>) {
        let advertise = local_mimes_for_offer(&mime_types, !files.is_empty());
        if !advertise.is_empty() {
            // A non-empty client offer replaces our selection, and with it the
            // offer we sent: nothing of it stays readable, and an offer still
            // being built for it is dropped rather than sent over the client's.
            // An empty offer only withdraws our proxy (for example on a tab
            // switch) and leaves any local selection untouched.
            self.selection_gen.set(self.selection_gen.get() + 1);
            *self.local.borrow_mut() = LocalOffer::default();
            self.transfers.abort_serving();
        }
        let previous = std::mem::replace(
            &mut *self.remote.borrow_mut(),
            RemoteOffer {
                serial,
                files,
                ..RemoteOffer::default()
            },
        );
        if let Some(spool) = previous.spool {
            retire(spool);
        }
        if let Some(c) = &self.compositor {
            c.offer(advertise, serial);
        }
    }

    fn on_request(&self, id: u32, serial: u32, item: ClipboardItem) {
        let Some(compositor) = &self.compositor else {
            self.transfers.refuse(id);
            return;
        };
        if self.local.borrow().serial != Some(serial) {
            tracing::debug!(id, serial, "clipboard request against a replaced offer");
            self.transfers.refuse(id);
            return;
        }
        match item {
            ClipboardItem::Mime(requested) => {
                let local = self.local.borrow();
                let Some(actual) = resolve_mime(&requested, &local.mime_types) else {
                    tracing::debug!(id, %requested, "clipboard request for an item not offered");
                    self.transfers.refuse(id);
                    return;
                };
                match compositor
                    .receive(actual.to_string())
                    .map_err(|e| e.to_string())
                    .and_then(|fd| pipe::Receiver::from_owned_fd(fd).map_err(|e| e.to_string()))
                {
                    Ok(rx) => self.transfers.serve(id, ReadSource(rx)),
                    Err(e) => {
                        tracing::warn!(id, error = %e, "clipboard receive failed");
                        self.transfers.refuse(id);
                    }
                }
            }
            ClipboardItem::File(_) => {
                let Some(path) = self.local.borrow().files.path_for(&item).map(PathBuf::from)
                else {
                    self.transfers.refuse(id);
                    return;
                };
                let transfers = self.transfers.clone();
                let local = self.local.clone();
                tokio::task::spawn_local(async move {
                    let opened = open_source(&path).await;
                    // A change of selection while the file opened has
                    // nothing to abort yet, so it is caught here instead.
                    if local.borrow().serial != Some(serial) {
                        tracing::debug!(
                            id,
                            serial,
                            "clipboard offer replaced while opening a file"
                        );
                        transfers.refuse(id);
                        return;
                    }
                    match opened {
                        Ok(src) => transfers.serve(id, src),
                        Err(e) => {
                            tracing::warn!(id, path = %path.display(), error = %e, "clipboard file open failed");
                            transfers.refuse(id);
                        }
                    }
                });
            }
        }
    }

    fn on_selection(&self, mime_types: Vec<String>) {
        let gen = self.selection_gen.get() + 1;
        self.selection_gen.set(gen);
        // A secret is offered as nothing, and nothing of it can be read.
        let mime_types = if is_sensitive(&mime_types) {
            Vec::new()
        } else {
            mime_types
        };
        *self.local.borrow_mut() = LocalOffer {
            serial: Some(gen as u32),
            mime_types: mime_types.clone(),
            files: LocalFiles::default(),
        };
        // What is being served is of the replaced selection.
        self.transfers.abort_serving();
        let offered = forwardable_mimes(&mime_types);
        // Read the file list as whichever file-list type the selection
        // advertises; the parser handles both bodies.
        let list_mime = mime_types.iter().find(|m| is_file_mime(m)).cloned();
        let uri_list =
            list_mime
                .zip(self.compositor.as_ref())
                .and_then(|(m, c)| match c.receive(m) {
                    Ok(fd) => Some(fd),
                    Err(e) => {
                        tracing::warn!(error = %e, "clipboard file-list receive failed");
                        None
                    }
                });
        let transfers = self.transfers.clone();
        let local = self.local.clone();
        let selection_gen = self.selection_gen.clone();
        tokio::task::spawn_local(async move {
            let files = match uri_list {
                Some(fd) => local_files_from_pipe(fd).await,
                None => LocalFiles::default(),
            };
            if selection_gen.get() != gen {
                return; // superseded while we were listing
            }
            let entries = files.entries.clone();
            local.borrow_mut().files = files;
            let _ = transfers
                .send(ClipboardMsg::Offer {
                    serial: gen as u32,
                    mime_types: offered,
                    files: entries,
                })
                .await;
        });
    }

    /// An application pastes `mime_type` from our selection for the client's
    /// offer `serial`. A paste of an offer replaced since is dropped, which
    /// closes the application's pipe: that offer is no longer the client's
    /// to serve.
    fn on_paste(&self, mime_type: String, fd: OwnedFd, serial: u32) {
        if self.remote.borrow().serial != serial {
            tracing::debug!(serial, %mime_type, "paste of a replaced clipboard offer");
            return;
        }
        let target = match pipe::Sender::from_owned_fd(fd) {
            Ok(tx) => tx,
            Err(e) => {
                tracing::warn!(error = %e, "paste target is not a pipe");
                return;
            }
        };
        let transfers = self.transfers.clone();
        if is_file_mime(&mime_type) {
            let (files, spooled, spool) = {
                let mut remote = self.remote.borrow_mut();
                if remote.files.is_empty() {
                    return;
                }
                if remote.spool.is_none() {
                    match Spool::create() {
                        Ok(s) => remote.spool = Some(Rc::new(s)),
                        Err(e) => {
                            tracing::warn!(error = %e, "clipboard spool dir");
                            return;
                        }
                    }
                }
                (
                    remote.files.clone(),
                    remote.spooled.clone(),
                    remote.spool.clone().expect("just created"),
                )
            };
            let (label, total) = describe_files(&files);
            self.jobs.run(label, total, |meter| async move {
                let paths = spooled
                    .get_or_try_init(|| fetch_files(&transfers, &files, serial, &spool, &meter))
                    .await?;
                let body = file_list_body(&mime_type, paths).unwrap_or_default();
                if let Err(e) = write_body(WriteSink(target), body).await {
                    tracing::debug!(error = %e, "paste target closed early");
                }
                Ok(())
            });
        } else {
            self.jobs
                .run(describe_mime(&mime_type), None, |meter| async move {
                    transfers
                        .fetch(
                            ClipboardItem::Mime(mime_type),
                            serial,
                            meter.wrap(PipeSink(target)),
                            Some(MAX_ITEM),
                        )
                        .await
                        .map(|_| ())
                });
        }
    }
}

/// Read the compositor's `text/uri-list` and list the files it names.
async fn local_files_from_pipe(fd: OwnedFd) -> LocalFiles {
    let Ok(mut rx) = pipe::Receiver::from_owned_fd(fd) else {
        return LocalFiles::default();
    };
    let mut body = Vec::new();
    let read = tokio::time::timeout(
        Duration::from_secs(5),
        (&mut rx)
            .take(URI_LIST_MAX as u64 + 1)
            .read_to_end(&mut body),
    )
    .await;
    if !matches!(read, Ok(Ok(_))) || body.len() > URI_LIST_MAX {
        tracing::warn!("clipboard uri-list unreadable or too large");
        return LocalFiles::default();
    }
    let paths = parse_uri_list(&String::from_utf8_lossy(&body));
    if paths.is_empty() {
        return LocalFiles::default();
    }
    match tokio::task::spawn_blocking(move || list_files(&paths)).await {
        Ok(Ok(files)) => files,
        Ok(Err(e)) => {
            tracing::warn!(error = %e, "clipboard files not offered");
            LocalFiles::default()
        }
        Err(_) => LocalFiles::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gliff_transport::clipboard::{outbound_channel, Side};
    use std::io::Read;
    use tokio::sync::mpsc;

    type Wire = mpsc::Receiver<(ClipboardMsg, Bytes)>;

    fn run(f: impl std::future::Future<Output = ()>) {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        tokio::task::LocalSet::new().block_on(&rt, f);
    }

    fn bridge() -> (Bridge, Wire) {
        let (out, wire) = outbound_channel();
        let jobs = Jobs::new(|_, _| {});
        (
            Bridge::new(Transfers::new(out, Side::Server), jobs, None),
            wire,
        )
    }

    async fn quiet(wire: &mut Wire) -> bool {
        tokio::time::timeout(Duration::from_millis(200), wire.recv())
            .await
            .is_err()
    }

    fn strs(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_marker_is_the_one_hypr_input_sets() {
        assert_eq!(
            gliff_proto::clipboard::OWN_SOURCE_MIME,
            hypr_input::OWN_SOURCE_MIME
        );
        assert_eq!(
            gliff_proto::clipboard::PASSWORD_HINT_MIME,
            hypr_input::PASSWORD_HINT_MIME
        );
    }

    #[test]
    fn a_secret_selection_is_offered_as_nothing() {
        let (bridge, mut wire) = bridge();
        run(async move {
            bridge.on_selection(strs(&["text/plain", "x-kde-passwordManagerHint"]));
            let (offer, _) = wire.recv().await.unwrap();
            assert!(matches!(
                offer,
                ClipboardMsg::Offer { ref mime_types, ref files, .. }
                    if mime_types.is_empty() && files.is_empty()
            ));
            assert!(bridge.local.borrow().mime_types.is_empty());
        });
    }

    #[test]
    fn the_clients_offer_revokes_ours() {
        let (bridge, mut wire) = bridge();
        run(async move {
            bridge.on_selection(strs(&["text/plain"]));
            // A transfer of our selection is in flight when the client's
            // offer takes over, before our own offer has gone out.
            let (_hold, source) = mpsc::channel::<std::io::Result<Bytes>>(1);
            bridge.transfers.serve(1, source);
            bridge.on_remote_offer(5, strs(&["text/plain"]), Vec::new());
            assert_eq!(bridge.local.borrow().serial, None);
            let (msg, _) = wire.recv().await.unwrap();
            assert_eq!(msg, ClipboardMsg::Abort { id: 1 });
            assert!(quiet(&mut wire).await, "the replaced offer was still sent");
        });
    }

    #[test]
    fn an_empty_remote_offer_keeps_the_hosts_selection() {
        let (bridge, mut wire) = bridge();
        run(async move {
            bridge.on_selection(strs(&["text/plain"]));
            let (offer, _) = wire.recv().await.unwrap();
            let ClipboardMsg::Offer { serial, .. } = offer else {
                panic!("expected offer, got {offer:?}");
            };
            bridge.on_remote_offer(5, Vec::new(), Vec::new());
            assert_eq!(bridge.local.borrow().serial, Some(serial));
            assert_eq!(bridge.local.borrow().mime_types, strs(&["text/plain"]));
        });
    }

    #[test]
    fn a_paste_of_a_replaced_offer_is_dropped() {
        let (bridge, mut wire) = bridge();
        run(async move {
            bridge.on_remote_offer(1, strs(&["text/plain"]), Vec::new());
            bridge.on_remote_offer(2, strs(&["text/plain"]), Vec::new());
            let paste = |serial| {
                let (reader, writer) = std::io::pipe().unwrap();
                bridge.on_compositor_event(ClipboardEvent::Paste {
                    mime_type: "text/plain".into(),
                    fd: writer.into(),
                    serial,
                });
                reader
            };
            let mut stale = paste(1);
            let mut rest = Vec::new();
            stale.read_to_end(&mut rest).unwrap();
            assert!(rest.is_empty());
            assert!(quiet(&mut wire).await, "a replaced offer was fetched");
            let _current = paste(2);
            let (msg, _) = wire.recv().await.unwrap();
            assert!(
                matches!(msg, ClipboardMsg::Request { serial: 2, .. }),
                "{msg:?}"
            );
        });
    }
}
