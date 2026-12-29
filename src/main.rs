//! Command dispatch and the background updater.
//!
//! The updater polls sources and imports changes. One embedding worker runs
//! alongside it, so inference does not block lexical updates; changes to the
//! index or configuration schedule another fill after the worker finishes, and
//! failed fills back off. `daemon stop` writes a request file the updater
//! polls for; configuration is not modified. Lock status is probed without
//! acquiring the lock.

mod cli;
mod config;
mod output;
mod providers;
mod query;
mod record;
mod redaction;
mod report;
mod semantic;
mod store;
#[cfg(test)]
mod test_support;
mod workspace;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use cli::{Cli, Command, Daemon, Format, Index, Progress, Refresh, Semantic, Sources};
use config::{Config, Source};
use report::{OverallStatus, Report, Running, State, Status};
use serde_json::json;
use std::{
    fs::{self, File, OpenOptions},
    io::{Write, stdin},
    os::{
        fd::{AsFd, AsRawFd},
        unix::{fs::MetadataExt, process::CommandExt},
    },
    path::Path,
    process::{Command as Process, Stdio},
    thread,
    time::{Duration, Instant},
};
use toml_edit::{ArrayOfTables, Table, value};

mod directories;
use directories::Directories;

fn daemon_running(root: &Path) -> Result<bool> {
    config::is_locked(root, DAEMON_LOCK)
}

const DAEMON_LOCK: &str = "daemon.lock";
// Resource locks stay with the index so different runtime directories and PID
// namespaces still coordinate. Holding the stop lock requests shutdown without
// leaving a stale request after the requesting process exits.
const DAEMON_STOP: &str = "daemon-stop.lock";
// Serialize takeover decisions with daemon ownership and version publication.
const DAEMON_START: &str = "daemon-start.lock";
// Failed fills start with a two-second retry delay and double up to this cap.
// A configuration edit retries at once.
const EMBEDDING_RETRY_CAP: Duration = Duration::from_secs(300);

fn start_daemon(config: &Config) -> Result<()> {
    if !config.automatic() {
        return Ok(());
    }
    let startup = DaemonStartup::acquire(&config.directories)?;
    match startup.decision(config)? {
        DaemonStartDecision::KeepRunning => return Ok(()),
        DaemonStartDecision::Takeover => startup.takeover()?,
        DaemonStartDecision::Spawn => {}
    }
    startup.spawn()
}

enum DaemonStartDecision {
    KeepRunning,
    Takeover,
    Spawn,
}

struct DaemonStartup<'a> {
    directories: &'a Directories,
    _lock: File,
}

impl<'a> DaemonStartup<'a> {
    fn acquire(directories: &'a Directories) -> Result<Self> {
        Ok(Self {
            directories,
            _lock: config::lock(&directories.data, DAEMON_START)?,
        })
    }

    fn decision(&self, config: &Config) -> Result<DaemonStartDecision> {
        if !daemon_running(&self.directories.data)? {
            return Ok(DaemonStartDecision::Spawn);
        }
        // A daemon from an older executable may keep accepting the old format.
        // Do not interrupt a current daemon while it is rebuilding that index.
        let current = fs::read_to_string(self.directories.data.join(DAEMON_LOCK))
            .is_ok_and(|version| version == env!("CARGO_PKG_VERSION"));
        if !config.settings().rebuild_incompatible
            || current
            || !store::ReadIndex::open(&self.directories.data)
                .err()
                .is_some_and(|error| store::incompatible(&error))
        {
            return Ok(DaemonStartDecision::KeepRunning);
        }
        Ok(DaemonStartDecision::Takeover)
    }

    fn takeover(&self) -> Result<()> {
        // The stop request ends before spawn, but startup remains serialized.
        stop_daemon(self.directories)
    }

    fn spawn(self) -> Result<()> {
        fs::create_dir_all(&self.directories.state)?;
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.directories.state.join("daemon.log"))?;
        let mut process = Process::new(std::env::current_exe()?);
        self.directories.child_environment(&mut process);
        let Some(daemon) = self.claim()? else {
            return Ok(());
        };
        // The same open-file-description lock covers spawn, exec and the update loop.
        process
            .args(["daemon", "run", "--inherit-lock"])
            .stdin(daemon.lock)
            .stdout(Stdio::null())
            .stderr(log);
        // The detached process owns no terminal or inherited pipe. Its file lock
        // prevents duplicate workers, including simultaneous background requests.
        unsafe {
            process.pre_exec(|| {
                if libc::setsid() < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut child = process.spawn()?;
        thread::spawn(move || {
            let _ = child.wait();
        });
        Ok(())
    }

    fn claim(self) -> Result<Option<RunningDaemon>> {
        let Some(mut lock) = config::try_lock(&self.directories.data, DAEMON_LOCK)? else {
            return Ok(None);
        };
        // On publication failure this local drops before the startup guard.
        lock.set_len(0)?;
        lock.write_all(env!("CARGO_PKG_VERSION").as_bytes())?;
        drop(self);
        Ok(Some(RunningDaemon { lock }))
    }
}

struct DaemonStopRequest<'a> {
    directories: &'a Directories,
    _lock: File,
}

impl<'a> DaemonStopRequest<'a> {
    fn acquire(directories: &'a Directories) -> Result<Self> {
        Ok(Self {
            directories,
            _lock: config::lock(&directories.data, DAEMON_STOP)?,
        })
    }

    fn wait(self) -> Result<()> {
        // Waiting for the request lock is outside this deadline.
        let deadline = Instant::now() + Duration::from_secs(15);
        while daemon_running(&self.directories.data)? {
            ensure!(
                Instant::now() < deadline,
                "background updater is still finishing its current update"
            );
            thread::sleep(Duration::from_millis(50));
        }
        semantic::server::stop(self.directories)
    }
}

fn stop_daemon(directories: &Directories) -> Result<()> {
    DaemonStopRequest::acquire(directories)?.wait()
}

struct RunningDaemon {
    lock: File,
}

impl RunningDaemon {
    fn from_stdin(directories: &Directories) -> Result<Self> {
        let lock = File::from(stdin().as_fd().try_clone_to_owned()?);
        let inherited = lock.metadata()?;
        let expected = fs::metadata(directories.data.join(DAEMON_LOCK))?;
        ensure!(
            (inherited.dev(), inherited.ino()) == (expected.dev(), expected.ino()),
            "expected the daemon lock on stdin"
        );
        // Reassert ownership on the same open description; another owner's lock conflicts.
        let lock =
            config::try_lock_file(lock)?.context("daemon lock belongs to another updater")?;
        // Only the close-on-exec duplicate may keep ownership. In particular, an
        // inference subprocess inheriting stdin must not keep a stopped updater alive.
        let null = File::open("/dev/null")?;
        if unsafe { libc::dup2(null.as_raw_fd(), libc::STDIN_FILENO) } < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(Self { lock })
    }

    fn exit(self, embedding: EmbeddingUpdater) {
        // Dropping a job detaches it. Lock release must not wait for a fill;
        // process exit ends outstanding work, including an in-flight batch.
        drop(embedding);
        drop(self);
    }
}

fn run_daemon(directories: &Directories, interval: u64, daemon: RunningDaemon) -> Result<()> {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // Large temporary allocations raise glibc's adaptive mmap/trim thresholds,
        // leaving tens of MiB in each retired import worker's arena. Fixing the
        // trim threshold also disables that adaptation; malloc_trim alone cannot
        // reclaim all of those pages. This process owns no inference runtime.
        unsafe { libc::mallopt(libc::M_TRIM_THRESHOLD, 128 * 1024) };
    }
    let mut embedding = EmbeddingUpdater::default();
    // Exiting ends the embedding thread with the process; an interrupted fill
    // keeps completed batches and the next updater resumes it.
    'running: while !daemon_stopping(directories)? {
        let config = Config::load(directories)?;
        embedding = embedding.collect();
        let update = update_iteration(&config);
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        if matches!(embedding.work, EmbeddingWork::Idle(_)) {
            // glibc can retain large freed import/planning arenas indefinitely.
            // Reclaim their pages between jobs, including after tokenizer expiry.
            unsafe { libc::malloc_trim(0) };
        }
        match update {
            Ok(Some(version)) => embedding = embedding.schedule(&config, &version),
            Ok(None) => {}
            Err(error) => eprintln!("background update: {error:#}"),
        }
        let deadline = Instant::now() + Duration::from_secs(interval.max(1));
        while Instant::now() < deadline {
            if daemon_stopping(directories)? {
                break 'running;
            }
            thread::sleep(Duration::from_millis(100));
        }
    }
    daemon.exit(embedding);
    Ok(())
}

fn daemon_stopping(directories: &Directories) -> Result<bool> {
    Ok(config::is_locked(&directories.data, DAEMON_STOP)?
        || !Config::load(directories)?.automatic())
}

fn update_iteration(config: &Config) -> Result<Option<store::ConversationRevision>> {
    let report = store::update(config, &config.sources()?, false)?;
    if !report.completed() {
        eprintln!("{}", serde_json::to_string(&report)?);
    }
    if config.settings().semantic_enabled {
        return store::semantic_version(&config.directories.data);
    }
    Ok(None)
}

/// One background embedding fill at a time. A fill runs when conversation inputs
/// or configuration differs from the last successful fill, or coverage is lost.
/// After a failure, unchanged configuration waits for a backoff delay before
/// the next attempt.
#[derive(Default)]
struct EmbeddingUpdater {
    work: EmbeddingWork,
    completed: Option<String>,
    failure: Option<Failure>,
}

enum EmbeddingWork {
    Idle(semantic::Planner),
    Running(EmbeddingJob),
}

impl Default for EmbeddingWork {
    fn default() -> Self {
        Self::Idle(semantic::Planner::default())
    }
}

struct Launch {
    state: String,
    configuration: String,
}

struct EmbeddingJob {
    launch: Launch,
    thread: thread::JoinHandle<(semantic::Planner, Result<()>)>,
}

enum FillObservation {
    NoMatchingCompletion(Launch),
    MatchingCompletion { launch: Launch, covered: bool },
}

impl FillObservation {
    fn read(
        config: &Config,
        history: &store::ConversationRevision,
        completed: Option<&str>,
    ) -> Result<Self> {
        let selection = semantic::Planner::selection_key(config)?;
        let launch = Launch {
            state: record::digest(&[history.as_str(), config.revision(), selection.as_str()]),
            configuration: config.revision().into(),
        };
        if completed == Some(&launch.state) {
            let covered = semantic::Planner::covered(config, &selection, history)?;
            Ok(Self::MatchingCompletion { launch, covered })
        } else {
            Ok(Self::NoMatchingCompletion(launch))
        }
    }

    fn pending(self) -> Option<Launch> {
        match self {
            Self::MatchingCompletion { covered: true, .. } => None,
            Self::MatchingCompletion {
                launch,
                covered: false,
            }
            | Self::NoMatchingCompletion(launch) => Some(launch),
        }
    }
}

struct RetryBackoff {
    configuration: String,
    delay: Duration,
}

impl RetryBackoff {
    fn after(previous: Option<&Failure>, configuration: String) -> Self {
        let delay = match previous {
            Some(failure) if failure.backoff.configuration == configuration => {
                (failure.backoff.delay * 2).min(EMBEDDING_RETRY_CAP)
            }
            _ => Duration::from_secs(2),
        };
        Self {
            configuration,
            delay,
        }
    }

    fn starting_at(self, now: Instant) -> Failure {
        Failure {
            retry_at: now + self.delay,
            backoff: self,
        }
    }
}

struct Failure {
    backoff: RetryBackoff,
    retry_at: Instant,
}

impl Failure {
    fn waiting(&self, configuration: &str, now: Instant) -> bool {
        self.backoff.configuration == configuration && now < self.retry_at
    }
}

impl EmbeddingUpdater {
    fn collect(mut self) -> Self {
        if let EmbeddingWork::Idle(planner) = &mut self.work {
            planner.release_idle();
            return self;
        }
        let job = match self.work {
            EmbeddingWork::Running(job) if job.thread.is_finished() => job,
            _ => return self,
        };
        let EmbeddingJob { launch, thread } = job;
        let (planner, result) = match thread.join() {
            Ok(returned) => returned,
            // A panic loses the planner owned by the thread. Normal errors keep it.
            Err(_) => (
                semantic::Planner::default(),
                Err(anyhow::anyhow!("worker panicked")),
            ),
        };
        self.work = EmbeddingWork::Idle(planner);
        let error = match result {
            Ok(()) => {
                self.completed = Some(launch.state);
                self.failure = None;
                return self;
            }
            Err(error) => format!("{error:#}"),
        };
        self.record_failure(launch.configuration, &error);
        self
    }

    fn record_failure(&mut self, configuration: String, error: &str) {
        let backoff = RetryBackoff::after(self.failure.as_ref(), configuration);
        eprintln!(
            "background embedding: {error}; retrying in {:?}",
            backoff.delay
        );
        self.failure = Some(backoff.starting_at(Instant::now()));
    }

    fn schedule(mut self, config: &Config, semantic_version: &store::ConversationRevision) -> Self {
        let EmbeddingWork::Idle(planner) = &mut self.work else {
            return self;
        };
        if self
            .failure
            .as_ref()
            .is_some_and(|failure| failure.waiting(config.revision(), Instant::now()))
        {
            return self;
        }
        let observation =
            match FillObservation::read(config, semantic_version, self.completed.as_deref()) {
                Ok(observation) => observation,
                Err(error) => {
                    self.record_failure(config.revision().to_owned(), &format!("{error:#}"));
                    return self;
                }
            };
        let Some(launch) = observation.pending() else {
            return self;
        };
        let mut planner = std::mem::take(planner);
        let worker_config = config.clone();
        // Remember the state this worker started with. A conversation change or
        // configuration edit schedules another fill after it finishes.
        // Refresh resolves its own reader and selection later, under semantic.lock.
        self.work = EmbeddingWork::Running(EmbeddingJob {
            launch,
            thread: thread::spawn(move || {
                let result = planner.refresh(&worker_config);
                (planner, result)
            }),
        });
        self
    }
}

fn dispatch(cli: &Cli, directories: &Directories) -> Result<Report> {
    let root = &directories.data;
    let config = Config::load(directories)?;
    match &cli.command {
        Command::EmbeddingWorker | Command::EmbeddingServer => {
            unreachable!("handled before command dispatch")
        }
        Command::Import {
            provider,
            path,
            all,
            full,
            progress,
        } => {
            let sources = if *all {
                config.sources()?
            } else {
                vec![Source {
                    name: "explicit".into(),
                    provider: provider.context("missing --provider")?,
                    root: path.clone().context("missing --path")?,
                }]
            };
            let import = if *full {
                store::update_full
            } else {
                store::update
            };
            Ok(Report::Import(import(
                &config,
                &sources,
                *progress == Progress::Json,
            )?))
        }
        Command::Search(args) => {
            let dates = query::date_bounds(&args.filters)?;
            if args.refresh == Refresh::Wait {
                let report = store::update(&config, &config.sources()?, false)?;
                if !report.completed() {
                    eprintln!("{}", serde_json::to_string(&report)?);
                }
            } else if args.refresh == Refresh::Background {
                start_daemon(&config)?;
            }
            Ok(Report::Search(query::search(&config, args, dates)?))
        }
        Command::Show { kind, id, window } => query::show(root, *kind, id, *window),
        Command::Locate { kind, id } => Ok(Report::Location(query::locate(&query::resolve(
            root, *kind, id,
        )?))),
        Command::List {
            kind,
            filters,
            limit,
            cursor,
            ..
        } => query::list(root, *kind, filters, *limit, cursor.as_deref()),
        Command::Sources { command } => match command {
            Sources::List => Ok(Report::Sources {
                sources: config.sources()?,
            }),
            Sources::Add {
                name,
                provider,
                root: source_root,
            } => {
                let provider = *provider;
                let source_root = source_root
                    .canonicalize()
                    .with_context(|| format!("opening {}", source_root.display()))?;
                Config::edit(directories, |doc| {
                    if doc.get("sources").and_then(|s| s.get("roots")).is_none() {
                        doc["sources"]["roots"] =
                            toml_edit::Item::ArrayOfTables(ArrayOfTables::new());
                    }
                    let roots = doc["sources"]["roots"]
                        .as_array_of_tables_mut()
                        .context("sources.roots must be an array of tables")?;
                    roots.retain(|r| r.get("name").and_then(|n| n.as_str()) != Some(name));
                    let mut table = Table::new();
                    table["name"] = value(name);
                    table["provider"] = value(provider.as_str());
                    table["root"] = value(source_root.to_string_lossy().as_ref());
                    roots.push(table);
                    Ok(())
                })?;
                Ok(Report::SourceAdded(Source {
                    name: name.clone(),
                    provider,
                    root: source_root,
                }))
            }
            Sources::Remove { name } => {
                Config::edit(directories, |doc| {
                    if let Some(roots) = doc
                        .get_mut("sources")
                        .and_then(|s| s.get_mut("roots"))
                        .and_then(|r| r.as_array_of_tables_mut())
                    {
                        roots.retain(|r| r.get("name").and_then(|n| n.as_str()) != Some(name));
                    }
                    Ok(())
                })?;
                Ok(Report::SourceRemoved {
                    removed: name.clone(),
                })
            }
        },
        Command::Semantic { command } => match command {
            Semantic::Enable { executor, model } => {
                let model = semantic::validate_selection(executor, model.as_deref())?;
                Config::edit(directories, |doc| {
                    doc["search"]["semantic"] = value(true);
                    doc["semantic"]["executor"] = value(executor);
                    doc["semantic"]["model"] = value(model);
                    Ok(())
                })?;
                Ok(Report::SemanticEnabled {
                    semantic: true,
                    executor: executor.clone(),
                    model: model.into(),
                })
            }
            Semantic::Disable => {
                Config::edit(directories, |doc| {
                    doc["search"]["semantic"] = value(false);
                    Ok(())
                })?;
                semantic::server::stop(directories)?;
                Ok(Report::SemanticDisabled { semantic: false })
            }
            Semantic::Status => Ok(Report::Semantic(semantic::status(&config).into())),
            Semantic::Rebuild => {
                semantic::rebuild(&config)?;
                Ok(Report::Semantic(semantic::status(&config).into()))
            }
        },
        Command::Index {
            command: Index::Status,
        } => Ok(Report::Lexical(store::status(&config).into())),
        Command::Index {
            command: Index::Mode { mode },
        } => {
            if let Some(mode) = mode {
                let config = Config::set_mode(directories, *mode)?;
                if config.automatic() {
                    start_daemon(&config)?;
                } else {
                    stop_daemon(directories)?;
                }
            }
            Ok(Report::Mode {
                mode: Config::load(directories)?.settings().indexing_mode,
            })
        }
        Command::Daemon { command } => match command {
            Daemon::Run {
                loop_interval_seconds,
                inherit_lock,
            } => {
                let daemon = if *inherit_lock {
                    Some(RunningDaemon::from_stdin(directories)?)
                } else {
                    DaemonStartup::acquire(directories)?.claim()?
                };
                if let Some(daemon) = daemon {
                    run_daemon(directories, *loop_interval_seconds, daemon)?;
                }
                Ok(Report::Stopped { stopped: true })
            }
            Daemon::Stop => {
                stop_daemon(directories)?;
                Ok(Report::Stopped { stopped: true })
            }
            Daemon::Status => Ok(Report::Daemon(Running {
                running: daemon_running(root)?,
            })),
        },
        Command::Setup { wait } => {
            let report = if *wait {
                let report = store::update(&config, &config.sources()?, false)?;
                semantic::refresh(&config)?;
                Report::Import(report)
            } else {
                Report::Setup { setup: true }
            };
            start_daemon(&config)?;
            Ok(report)
        }
        Command::Status => {
            let lexical: Status<_> = store::status(&config).into();
            let semantic: Status<_> = semantic::status(&config).into();
            let ready = matches!(&lexical, Status::Available(status) if status.state == State::Ready)
                && matches!(&semantic, Status::Available(status) if matches!(status.state, State::Ready | State::Disabled));
            Ok(Report::Status(OverallStatus {
                directories: directories.clone(),
                indexing_mode: config.settings().indexing_mode,
                daemon: Running {
                    running: daemon_running(root)?,
                },
                ready,
                lexical,
                semantic,
            }))
        }
    }
}

fn main() {
    // Transcripts may contain credentials. Restrict indexes, configuration,
    // logs and exports to the current user.
    unsafe {
        libc::umask(0o077);
    }
    let cli = Cli::parse();
    if matches!(cli.command, Command::EmbeddingServer) {
        if Directories::resolve()
            .and_then(|directories| semantic::server::run(&directories))
            .is_err()
        {
            std::process::exit(1);
        }
        return;
    }
    if matches!(cli.command, Command::EmbeddingWorker) {
        if let Err(error) = semantic::worker::run() {
            eprintln!("trwl embedding worker: {error:#}");
            std::process::exit(1);
        }
        return;
    }
    let result = Directories::resolve()
        .and_then(|directories| dispatch(&cli, &directories))
        .and_then(|value| {
            let output = output::render(&value, cli.format)?;
            if let Some(path) = &cli.out {
                fs::write(path, output)?;
            } else {
                std::io::stdout().lock().write_all(output.as_bytes())?;
            }
            Ok(())
        });
    if let Err(error) = result {
        if matches!(cli.format, Format::Json | Format::Jsonl) {
            let detail = match error.downcast_ref::<cli::ReferenceError>() {
                Some(reference) => reference.structured.clone(),
                None => format!("{error:#}"),
            };
            eprintln!("{}", json!({"error": detail}));
        } else {
            eprintln!("trwl: {error:#}");
        }
        std::process::exit(1);
    }
}

#[cfg(test)]
mod updater_tests {
    use super::*;

    use crate::test_support::embedding_config;

    fn configuration() -> (tempfile::TempDir, Config) {
        let directory = tempfile::tempdir().unwrap();
        let config = embedding_config(
            &Directories::isolated(directory.path()),
            "http://127.0.0.1:1",
            "test",
        );
        (directory, config)
    }

    fn revision(value: &str) -> store::ConversationRevision {
        store::ConversationRevision::from_storage(value.into())
    }

    fn wait_for_job(updater: &EmbeddingUpdater) {
        let EmbeddingWork::Running(job) = &updater.work else {
            panic!("expected a running job");
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        while !job.thread.is_finished() {
            assert!(Instant::now() < deadline, "embedding job did not finish");
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn only_a_matching_covered_completion_suppresses_launch() {
        let launch = || Launch {
            state: "current".into(),
            configuration: "config".into(),
        };
        assert!(
            FillObservation::NoMatchingCompletion(launch())
                .pending()
                .is_some()
        );
        for covered in [true, false] {
            let observation = FillObservation::MatchingCompletion {
                launch: launch(),
                covered,
            };
            assert_eq!(observation.pending().is_none(), covered);
        }
    }

    #[test]
    fn retry_deadlines_double_to_the_cap_and_reset_on_edit() {
        let now = Instant::now();
        let mut previous = None;
        for seconds in [2, 4, 8, 16, 32, 64, 128, 256, 300, 300] {
            let retry = RetryBackoff::after(previous.as_ref(), "original".into()).starting_at(now);
            assert_eq!(retry.retry_at, now + Duration::from_secs(seconds));
            assert!(retry.waiting("original", retry.retry_at - Duration::from_millis(1)));
            assert!(!retry.waiting("original", retry.retry_at));
            assert!(!retry.waiting("edited", now));
            previous = Some(retry);
        }
        let retry = RetryBackoff::after(previous.as_ref(), "edited".into()).starting_at(now);
        assert_eq!(retry.retry_at, now + Duration::from_secs(2));
    }

    #[test]
    fn selection_failure_backoff_tracks_the_complete_configuration() {
        let (_directory, valid) = configuration();
        let config = embedding_config(&valid.directories, "invalid", "test");
        let mut updater = EmbeddingUpdater::default().schedule(&config, &revision("input-1"));
        assert!(matches!(updater.work, EmbeddingWork::Idle(_)));
        let failure = updater.failure.as_ref().unwrap();
        assert_eq!(failure.backoff.delay, Duration::from_secs(2));
        let retry_at = failure.retry_at;
        let failed_configuration = failure.backoff.configuration.clone();

        let input = revision("input-2");
        updater = updater.schedule(&config, &input);
        assert_eq!(updater.failure.as_ref().unwrap().retry_at, retry_at);
        assert!(matches!(updater.work, EmbeddingWork::Idle(_)));
        updater.failure.as_mut().unwrap().retry_at = Instant::now();
        updater = updater.schedule(&config, &input);
        let failure = updater.failure.as_ref().unwrap();
        assert_eq!(failure.backoff.delay, Duration::from_secs(4));
        assert!(!failure.waiting(valid.revision(), Instant::now()));
        assert!(
            FillObservation::read(&valid, &input, None)
                .unwrap()
                .pending()
                .is_some()
        );
        assert!(failure.waiting(config.revision(), Instant::now()));

        let changed = Config::edit(&config.directories, |doc| {
            doc.set_trailing("\n# configuration edit\n");
            Ok(())
        })
        .unwrap();
        updater = updater.schedule(&changed, &input);
        let failure = updater.failure.as_ref().unwrap();
        assert_ne!(failure.backoff.configuration, failed_configuration);
        assert_eq!(failure.backoff.delay, Duration::from_secs(2));
        assert!(matches!(updater.work, EmbeddingWork::Idle(_)));
    }

    #[test]
    fn completion_uses_launch_identity_after_configuration_changes() {
        let (_directory, config) = configuration();
        let lock = config::lock(&config.directories.cache, "semantic.lock").unwrap();
        let mut updater = EmbeddingUpdater::default();
        updater.record_failure("previous configuration".into(), "previous failure");
        updater = updater.schedule(
            &config,
            &crate::store::ConversationRevision::from_storage("launch-input".into()),
        );
        let EmbeddingWork::Running(job) = &updater.work else {
            panic!("expected a running job");
        };
        let launch_state = job.launch.state.clone();
        let changed = embedding_config(&config.directories, "invalid", "test");
        let next = revision("new-input");
        updater = updater.collect().schedule(&changed, &next);
        assert!(
            matches!(&updater.work, EmbeddingWork::Running(job) if job.launch.state == launch_state)
        );
        assert_eq!(
            updater.failure.as_ref().unwrap().backoff.delay,
            Duration::from_secs(2)
        );
        drop(lock);
        wait_for_job(&updater);
        updater = updater.schedule(&changed, &next);
        assert!(
            matches!(&updater.work, EmbeddingWork::Running(job) if job.launch.state == launch_state)
        );
        updater = updater.collect();
        assert_eq!(updater.completed.as_ref(), Some(&launch_state));
        assert!(updater.failure.is_none());
        for input in [revision("launch-input"), next.clone()] {
            assert!(
                FillObservation::read(&config, &input, updater.completed.as_deref())
                    .unwrap()
                    .pending()
                    .is_some()
            );
        }
        updater = updater.schedule(&changed, &next);
        assert!(matches!(updater.work, EmbeddingWork::Idle(_)));
        assert!(
            !updater
                .failure
                .as_ref()
                .unwrap()
                .waiting(config.revision(), Instant::now())
        );
        assert!(updater.failure.is_some());
    }

    #[test]
    fn failed_and_panicked_jobs_retry_the_saved_configuration() {
        let (_directory, config) = configuration();
        let configuration = config.revision().to_owned();
        for panics in [false, true] {
            let mut updater = EmbeddingUpdater {
                work: EmbeddingWork::Running(EmbeddingJob {
                    launch: Launch {
                        state: "failed launch".into(),
                        configuration: configuration.clone(),
                    },
                    thread: thread::spawn(move || {
                        assert!(!panics, "injected embedding panic");
                        (
                            semantic::Planner::default(),
                            Err(anyhow::anyhow!("injected failure")),
                        )
                    }),
                }),
                completed: Some("prior success".into()),
                failure: None,
            };
            wait_for_job(&updater);
            let collected_at = Instant::now();
            updater = updater.collect();
            assert_eq!(updater.completed.as_deref(), Some("prior success"));
            let failure = updater.failure.as_ref().unwrap();
            assert_eq!(failure.backoff.configuration, configuration);
            assert_eq!(failure.backoff.delay, Duration::from_secs(2));
            assert!(failure.retry_at >= collected_at + Duration::from_secs(2));
            updater = updater.schedule(&config, &revision("retry-input"));
            assert!(matches!(updater.work, EmbeddingWork::Idle(_)));
            let changed =
                embedding_config(&config.directories, "http://127.0.0.1:1", "other-model");
            updater = updater.schedule(
                &changed,
                &crate::store::ConversationRevision::from_storage("retry-input".into()),
            );
            assert_eq!(updater.completed.as_deref(), Some("prior success"));
            assert_eq!(
                updater.failure.as_ref().unwrap().backoff.configuration,
                configuration
            );
            wait_for_job(&updater);
            updater = updater.collect();
            assert!(updater.failure.is_none());
            assert!(
                FillObservation::read(
                    &changed,
                    &revision("retry-input"),
                    updater.completed.as_deref()
                )
                .unwrap()
                .pending()
                .is_some()
            );
        }
    }
}
