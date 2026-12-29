use crate::record::{ContentScope, EventType, IndexMode, Provider, TRWL_ID_LEN};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "trwl", version, about = "Search coding agent history")]
pub struct Cli {
    #[arg(long, value_enum, default_value = "text", global = true)]
    pub format: Format,
    #[arg(long, global = true)]
    pub out: Option<PathBuf>,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
pub enum Format {
    /// Human-readable labels and transcripts
    Text,
    /// One JSON document containing all rows and metadata
    Json,
    /// One JSON record per row, followed by collection metadata
    Jsonl,
    /// Human-readable output with Markdown headings
    Markdown,
}

#[derive(Subcommand)]
pub enum Command {
    Search(Search),
    Import {
        #[arg(long, value_enum, required_unless_present = "all")]
        provider: Option<Provider>,
        #[arg(long, required_unless_present = "all")]
        path: Option<PathBuf>,
        #[arg(long)]
        all: bool,
        /// Reparse every input instead of resuming from stored parser state
        #[arg(long)]
        full: bool,
        #[arg(long, value_enum, default_value = "none")]
        progress: Progress,
    },
    Show {
        #[arg(value_enum)]
        kind: Entity,
        /// trwl:event:ID or trwl:session:ID (unambiguous abbreviations allowed),
        /// a bare trwl ID, or a complete native session ID
        id: String,
        #[arg(long, default_value_t = 0)]
        window: usize,
    },
    Locate {
        #[arg(value_enum)]
        kind: Entity,
        /// trwl:event:ID or trwl:session:ID (unambiguous abbreviations allowed),
        /// a bare trwl ID, or a complete native session ID
        id: String,
    },
    List {
        #[arg(value_enum)]
        kind: ListKind,
        #[command(flatten)]
        filters: Filters,
        #[arg(long, default_value_t = 100)]
        limit: usize,
        #[arg(long)]
        cursor: Option<String>,
    },
    Sources {
        #[command(subcommand)]
        command: Sources,
    },
    /// Configure semantic search and inspect embedding coverage
    Semantic {
        #[command(subcommand)]
        command: Semantic,
    },
    /// Inspect lexical readiness and set indexing mode
    Index {
        #[command(subcommand)]
        command: Index,
    },
    Daemon {
        #[command(subcommand)]
        command: Daemon,
    },
    Setup {
        #[arg(long)]
        wait: bool,
    },
    /// Inspect lexical and semantic readiness without starting indexing
    Status,
    #[command(hide = true)]
    EmbeddingWorker,
    #[command(hide = true)]
    EmbeddingServer,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Entity {
    Event,
    Session,
}

#[derive(Clone, Debug)]
pub enum Reference {
    Trwl(String),
    Bare(String),
}

impl Reference {
    pub fn id(&self) -> &str {
        match self {
            Self::Trwl(id) | Self::Bare(id) => id,
        }
    }
}

// Runtime errors are also emitted as JSON, where IDs must stay bare.
#[derive(Debug)]
pub struct ReferenceError {
    human: String,
    pub structured: String,
}

impl std::fmt::Display for ReferenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.human)
    }
}

impl std::error::Error for ReferenceError {}

fn valid_id(id: &str) -> bool {
    (1..=TRWL_ID_LEN).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_hexdigit())
}

impl Entity {
    fn prefix(self) -> &'static str {
        match self {
            Self::Event => "trwl:event:",
            Self::Session => "trwl:session:",
        }
    }

    pub fn reference(self, id: &str) -> String {
        format!("{}{id}", self.prefix())
    }

    pub fn reference_error(self, id: &str, message: impl Fn(&str) -> String) -> ReferenceError {
        ReferenceError {
            human: if valid_id(id) {
                message(&self.reference(id))
            } else {
                message(id)
            },
            structured: message(id),
        }
    }

    pub fn parse_reference(self, value: &str) -> anyhow::Result<Reference> {
        let Some(id) = value.strip_prefix(self.prefix()) else {
            if value.starts_with(Self::Event.prefix()) || value.starts_with(Self::Session.prefix())
            {
                anyhow::bail!("expected {}ID, got {value:?}", self.prefix());
            }
            return Ok(Reference::Bare(value.into()));
        };
        anyhow::ensure!(
            valid_id(id),
            "invalid trwl reference {value:?}: expected 1 to {TRWL_ID_LEN} hexadecimal digits"
        );
        Ok(Reference::Trwl(id.into()))
    }

    fn complete_reference(self, value: &str) -> anyhow::Result<Reference> {
        let reference = self.parse_reference(value)?;
        if let Reference::Trwl(id) = &reference {
            anyhow::ensure!(
                id.len() == TRWL_ID_LEN,
                "expected a complete {}ID ({TRWL_ID_LEN} hexadecimal digits)",
                self.prefix()
            );
        }
        Ok(reference)
    }
}

fn session_filter(value: &str) -> anyhow::Result<Reference> {
    Entity::Session.complete_reference(value)
}

#[derive(Clone, Copy, ValueEnum)]
pub enum ListKind {
    Events,
    Sessions,
}
#[derive(Clone, Copy, ValueEnum, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Lexical,
    Semantic,
    Hybrid,
}
#[derive(Clone, Copy, ValueEnum, PartialEq)]
pub enum Refresh {
    Off,
    Wait,
    Background,
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
pub enum Progress {
    None,
    Json,
}

#[derive(Args)]
pub struct Search {
    pub query: String,
    #[arg(long)]
    pub term: Vec<String>,
    #[arg(long, value_enum, default_value = "lexical")]
    pub backend: Backend,
    #[arg(long, value_enum, default_value = "background")]
    pub refresh: Refresh,
    #[arg(long)]
    pub events: bool,
    #[arg(long, default_value_t = 20)]
    pub limit: usize,
    #[command(flatten)]
    pub filters: Filters,
}

#[derive(Clone, Debug)]
pub enum CompactionAnchor {
    Latest,
    Event(String),
}

impl std::str::FromStr for CompactionAnchor {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "latest" => Ok(Self::Latest),
            "" => anyhow::bail!("expected 'latest' or a trwl compaction event ID"),
            _ => match Entity::Event.complete_reference(value)? {
                Reference::Trwl(id) | Reference::Bare(id) => Ok(Self::Event(id)),
            },
        }
    }
}

#[derive(Args, Default)]
pub struct Filters {
    #[arg(long, value_enum)]
    pub provider: Vec<Provider>,
    /// Select a complete trwl:session:ID, bare trwl session ID or native session ID
    #[arg(long, value_parser = session_filter)]
    pub session: Option<Reference>,
    /// Exclude a complete trwl:session:ID, bare trwl session ID or native session ID
    #[arg(long, value_parser = session_filter)]
    pub exclude_session: Vec<Reference>,
    /// Select canonical workspace roots with case-insensitive pathname globs;
    /// repeat to combine with OR. Defaults to the current workspace. Quote '**'
    /// to search all history, including unresolved roots. '*' stays within one
    /// path component; '**' spans directories. Escape glob metacharacters with
    /// '\' to name a directory containing them. Literal directories resolve to
    /// their workspace roots; other globs match full canonical paths.
    #[arg(long, value_name = "PATTERN")]
    pub workspace: Vec<crate::workspace::Pattern>,
    #[arg(long)]
    pub since: Option<String>,
    #[arg(long)]
    pub until: Option<String>,
    /// Select events strictly after a compaction in transcript order. Use a complete
    /// trwl:event:ID (or bare event ID) to select its session, or 'latest' for each session's last boundary.
    /// Sessions without a boundary do not match 'latest'.
    /// Boundaries are resolved independently of date and content filters.
    #[arg(long, value_name = "latest|EVENT_ID")]
    pub after_compaction: Option<CompactionAnchor>,
    /// Select events strictly before a compaction in transcript order. Use a complete
    /// trwl:event:ID (or bare event ID) to select its session, or 'latest' for each session's last boundary.
    /// Sessions without a boundary do not match 'latest'.
    /// Boundaries are resolved independently of date and content filters.
    #[arg(long, value_name = "latest|EVENT_ID")]
    pub before_compaction: Option<CompactionAnchor>,
    #[arg(long, value_enum)]
    pub event_type: Option<EventType>,
    #[arg(long, value_enum, default_value = "all")]
    pub content_scope: ContentScope,
    #[arg(long)]
    pub file: Option<String>,
    #[arg(long)]
    pub primary_only: bool,
    #[arg(long)]
    pub include_current_session: bool,
}

#[derive(Subcommand)]
pub enum Sources {
    Add {
        name: String,
        #[arg(long, value_enum)]
        provider: Provider,
        #[arg(long)]
        root: PathBuf,
    },
    List,
    Remove {
        name: String,
    },
}
#[derive(Subcommand)]
pub enum Semantic {
    Enable {
        #[arg(long, default_value = "builtin")]
        executor: String,
        #[arg(long)]
        model: Option<String>,
    },
    Disable,
    /// Rebuild all embeddings, or resume an interrupted full build
    Rebuild,
    /// Inspect embedding coverage of indexed history without running inference
    Status,
}
#[derive(Subcommand)]
pub enum Index {
    Mode {
        #[arg(value_enum)]
        mode: Option<IndexMode>,
    },
    /// Compare configured/discovered inputs with the published lexical index
    Status,
}
#[derive(Subcommand)]
pub enum Daemon {
    Run {
        #[arg(long, hide = true)]
        inherit_lock: bool,
        #[arg(long, default_value_t = 2)]
        loop_interval_seconds: u64,
    },
    Stop,
    Status,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dead_options_and_invalid_selectors_are_rejected() {
        for args in [
            vec!["trwl", "--quiet", "search", "needle"],
            vec!["trwl", "--color", "never", "search", "needle"],
            vec!["trwl", "show", "event", "id", "--mode", "log"],
            vec!["trwl", "list", "events", "--content", "full"],
            vec![
                "trwl",
                "import",
                "--provider",
                "codex",
                "--path",
                "input",
                "--progress",
                "wrong",
            ],
            vec!["trwl", "import", "--provider", "wrong", "--path", "input"],
            vec!["trwl", "index", "mode", "wrong"],
            vec!["trwl", "search", "needle", "--content-scope", "wrong"],
            vec!["trwl", "search", "needle", "--event-type", "wrong"],
        ] {
            assert!(Cli::try_parse_from(&args).is_err(), "{args:?}");
        }
        for provider in ["claude-code", "copilot-cli", "copilot_cli"] {
            assert!(
                Cli::try_parse_from([
                    "trwl",
                    "import",
                    "--provider",
                    provider,
                    "--path",
                    "input",
                    "--progress",
                    "json"
                ])
                .is_ok()
            );
        }
    }
}
