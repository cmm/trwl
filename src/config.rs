use crate::record::{IndexMode, Provider};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    os::fd::AsRawFd,
    path::{Path, PathBuf},
};
use toml_edit::{Document, DocumentMut, Table, value};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Source {
    pub name: String,
    pub provider: Provider,
    pub root: PathBuf,
}

#[derive(Clone)]
pub struct Config {
    pub directories: crate::directories::Directories,
    settings: Settings,
    revision: String,
    configured_sources: Result<Vec<Source>, toml_edit::de::Error>,
}

#[derive(Clone)]
pub struct Settings {
    pub indexing_mode: IndexMode,
    pub rebuild_incompatible: bool,
    pub semantic_enabled: bool,
    pub embedding_executor: String,
    pub embedding_model: Option<String>,
    discover_sources: bool,
}

impl Settings {
    fn decode(document: &Table) -> Result<Self> {
        let item = |table: &str, key: &str| document.get(table)?.get(key);
        let flag = |table, key, default| {
            item(table, key).map_or(Ok(default), |v| {
                v.as_bool()
                    .with_context(|| format!("{table}.{key} must be a boolean"))
            })
        };
        let mode = item("indexing", "mode").map_or(Ok(IndexMode::Auto), |v| {
            v.as_str()
                .context("indexing.mode must be a string")?
                .parse()
        })?;
        let semantic_string = |key| item("semantic", key).and_then(toml_edit::Item::as_str);
        Ok(Self {
            indexing_mode: mode,
            rebuild_incompatible: flag("indexing", "rebuild_incompatible", false)?,
            discover_sources: flag("sources", "automatic", true)?,
            semantic_enabled: item("search", "semantic")
                .and_then(toml_edit::Item::as_bool)
                .unwrap_or(false),
            embedding_executor: semantic_string("executor").unwrap_or("builtin").into(),
            embedding_model: semantic_string("model").map(str::to_owned),
        })
    }
}

fn read_document(path: &Path) -> Result<Document<String>> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(error.into()),
    };
    Document::parse(text).with_context(|| format!("parsing {}", path.display()))
}

impl Config {
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    pub fn revision(&self) -> &str {
        &self.revision
    }

    pub fn load(directories: &crate::directories::Directories) -> Result<Self> {
        let document = read_document(&directories.config.join("config.toml"))?;
        let revision = crate::record::digest(&[document.raw()]);
        Self::decode(directories, document, revision)
    }

    fn decode(
        directories: &crate::directories::Directories,
        document: impl std::ops::Deref<Target = Table> + Into<toml_edit::de::Deserializer>,
        revision: String,
    ) -> Result<Self> {
        #[derive(Deserialize, Default)]
        struct Sources {
            #[serde(default)]
            roots: Vec<Source>,
        }
        #[derive(Deserialize)]
        struct Entries {
            #[serde(default)]
            sources: Sources,
        }

        Ok(Self {
            directories: directories.clone(),
            settings: Settings::decode(&document)?,
            revision,
            // A malformed import source must not disable queries on indexed history.
            configured_sources: toml_edit::de::from_document::<Entries>(document)
                .map(|entries| entries.sources.roots),
        })
    }

    pub fn automatic(&self) -> bool {
        self.settings.indexing_mode == IndexMode::Auto
    }

    pub fn edit(
        directories: &crate::directories::Directories,
        edit: impl FnOnce(&mut DocumentMut) -> Result<()>,
    ) -> Result<Self> {
        let _lock = lock(&directories.config, "config.lock")?;
        let path = directories.config.join("config.toml");
        let mut document = read_document(&path)?.into_mut();
        Settings::decode(&document)?;
        edit(&mut document)?;
        let text = document.to_string();
        let config = Self::decode(directories, document, crate::record::digest(&[&text]))?;
        atomic_write(&path, text.as_bytes())?;
        Ok(config)
    }

    pub fn set_mode(
        directories: &crate::directories::Directories,
        mode: IndexMode,
    ) -> Result<Self> {
        Self::edit(directories, |doc| {
            doc["indexing"]["mode"] = value(mode.as_str());
            Ok(())
        })
    }

    pub fn sources(&self) -> Result<Vec<Source>> {
        self.sources_with(
            || {
                std::env::var_os("HOME")
                    .map(PathBuf::from)
                    .context("HOME is unset")
            },
            |name, fallback| {
                std::env::var_os(name)
                    .map(PathBuf::from)
                    .filter(|path| name != "XDG_DATA_HOME" || path.is_absolute())
                    .unwrap_or(fallback)
            },
        )
    }

    fn sources_with(
        &self,
        home: impl FnOnce() -> Result<PathBuf>,
        env_path: impl Fn(&str, PathBuf) -> PathBuf,
    ) -> Result<Vec<Source>> {
        let mut sources = self.configured_sources.clone()?;
        if self.settings.discover_sources {
            let home = home()?;
            for (provider, root) in [
                (
                    Provider::Opencode,
                    env_path("XDG_DATA_HOME", home.join(".local/share"))
                        .join("opencode/opencode.db"),
                ),
                (
                    Provider::Codex,
                    env_path("CODEX_HOME", home.join(".codex")).join("sessions"),
                ),
                (Provider::Pi, home.join(".pi/agent/sessions")),
                (
                    Provider::Claude,
                    env_path("CLAUDE_CONFIG_DIR", home.join(".claude")).join("projects"),
                ),
                (Provider::CopilotCli, home.join(".copilot/session-state")),
            ] {
                if root.exists() {
                    sources.push(Source {
                        name: format!("discovered-{provider}"),
                        provider,
                        root,
                    });
                }
            }
        }
        Ok(sources)
    }
}

fn open_lock(root: &Path, name: &str) -> Result<File> {
    fs::create_dir_all(root)?;
    Ok(OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(root.join(name))?)
}

/// Apply an open-file-description lock command to the whole file. OFD locks
/// belong to the open file, like `flock`, but `F_OFD_GETLK` can test for a
/// holder without acquiring the lock.
fn whole_file_lock(file: &File, command: libc::c_int) -> std::io::Result<libc::flock> {
    // SAFETY: flock is plain data; zero start and length cover the whole file.
    let mut lock: libc::flock = unsafe { std::mem::zeroed() };
    lock.l_type = libc::F_WRLCK as _;
    lock.l_whence = libc::SEEK_SET as _;
    loop {
        // SAFETY: the descriptor is open for the duration of the call.
        if unsafe { libc::fcntl(file.as_raw_fd(), command, &mut lock) } == 0 {
            return Ok(lock);
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

/// Wait for an exclusive lock on `root/name`; dropping the file releases it.
pub fn lock(root: &Path, name: &str) -> Result<File> {
    let file = open_lock(root, name)?;
    whole_file_lock(&file, libc::F_OFD_SETLKW)?;
    Ok(file)
}

/// Take an exclusive lock on `root/name` unless another open file holds it.
pub fn try_lock(root: &Path, name: &str) -> Result<Option<File>> {
    try_lock_file(open_lock(root, name)?)
}

pub fn try_lock_file(file: File) -> Result<Option<File>> {
    match whole_file_lock(&file, libc::F_OFD_SETLK) {
        Ok(_) => Ok(Some(file)),
        Err(error) if matches!(error.raw_os_error(), Some(libc::EAGAIN | libc::EACCES)) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Report whether a lock on `root/name` is held, without taking it.
pub fn is_locked(root: &Path, name: &str) -> Result<bool> {
    let file = match File::open(root.join(name)) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    let lock = whole_file_lock(&file, libc::F_OFD_GETLK)?;
    Ok(i32::from(lock.l_type) != libc::F_UNLCK)
}

pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().context("output has no parent directory")?;
    fs::create_dir_all(parent)?;
    let temp = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&temp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::rename(&temp, path)?;
    File::open(parent)?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_discovery_uses_overrides_defaults_and_existing_paths() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let xdg = dir.path().join("xdg");
        let codex = dir.path().join("codex");
        let claude = dir.path().join("claude");
        let expected = [
            (Provider::Opencode, xdg.join("opencode/opencode.db")),
            (Provider::Codex, codex.join("sessions")),
            (Provider::Pi, home.join(".pi/agent/sessions")),
            (Provider::Claude, claude.join("projects")),
            (Provider::CopilotCli, home.join(".copilot/session-state")),
        ];
        for (provider, path) in &expected {
            if *provider == Provider::Opencode {
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, "").unwrap();
            } else {
                fs::create_dir_all(path).unwrap();
            }
        }
        let config = Config::load(&crate::directories::Directories::isolated(dir.path())).unwrap();
        let env = |name: &str, fallback: PathBuf| match name {
            "XDG_DATA_HOME" => xdg.clone(),
            "CODEX_HOME" => codex.clone(),
            "CLAUDE_CONFIG_DIR" => claude.clone(),
            _ => fallback,
        };
        let sources = config.sources_with(|| Ok(home.clone()), env).unwrap();
        assert_eq!(
            sources
                .iter()
                .map(|s| (s.provider, s.root.clone()))
                .collect::<Vec<_>>(),
            expected
        );
        let defaults = config
            .sources_with(|| Ok(home.clone()), |_, fallback| fallback)
            .unwrap();
        assert_eq!(
            defaults.iter().map(|s| s.provider).collect::<Vec<_>>(),
            [Provider::Pi, Provider::CopilotCli]
        );
        let configured = Config::edit(&config.directories, |doc| {
            *doc = "[sources]
automatic = false
[[sources.roots]]
name = 'explicit'
provider = 'claude-code'
root = 'missing'
"
            .parse()
            .unwrap();
            Ok(())
        })
        .unwrap();
        let sources = configured
            .sources_with(
                || anyhow::bail!("HOME must not be needed"),
                |_, _| panic!("discovery disabled"),
            )
            .unwrap();
        assert_eq!(sources.len(), 1);
        assert_eq!(sources[0].provider, Provider::Claude);
        assert_eq!(sources[0].root, PathBuf::from("missing"));
    }

    #[test]
    fn lock_probe_does_not_take_the_lock() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        assert!(!is_locked(root, "test.lock").unwrap());
        let held = try_lock(root, "test.lock").unwrap().expect("free lock");
        // Locks belong to open files, so a second open in this process conflicts.
        assert!(is_locked(root, "test.lock").unwrap());
        assert!(try_lock(root, "test.lock").unwrap().is_none());
        drop(held);
        assert!(!is_locked(root, "test.lock").unwrap());
        // Probing a free lock leaves it free for the next taker.
        let again = try_lock(root, "test.lock").unwrap();
        assert!(again.is_some());
    }
}
