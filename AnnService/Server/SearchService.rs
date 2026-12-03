//! SPTAG search server components (`ServiceSettings`, `ServiceContext`, `QueryParser`,
//! `SearchExecutionContext`, `SearchExecutor`, `SearchService`) ported 1:1 from
//! `AnnService/inc/Server/*` and `AnnService/src/Server/*`.

use crate::Socket::packet::{
    ConnectionID, Packet, PacketHandler, PacketHandlerMap, PacketProcessStatus, PacketType,
    INVALID_CONNECTION_ID,
};
use crate::Socket::remote_search_query::{
    vector_elements_to_bytes, IndexSearchResult, QueryType, RemoteQuery, RemoteSearchResult,
    ResultStatus,
};
use crate::Socket::connection::SocketServer;
use parking_lot::{Condvar, Mutex};
use crate::Core::{
    base64_decode_bytes, convert, str_utils, DimensionType, ErrorCode, IniReader, QueryResult,
    SizeType, SptagResult, StringConvert, VectorElement, VectorIndex, VectorValueType,
};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::Semaphore;

/// Server configuration matching `SPTAG::Service::ServiceSettings` (`ServiceSettings.h/.cpp`).
#[derive(Debug, Clone)]
pub struct ServiceSettings {
    pub listen_addr: String,
    pub listen_port: String,
    pub default_max_result_number: SizeType,
    pub vector_separator: String,
    pub thread_num: usize,
    pub socket_thread_num: usize,
}

impl Default for ServiceSettings {
    fn default() -> Self {
        Self {
            listen_addr: "0.0.0.0".to_string(),
            listen_port: "8000".to_string(),
            default_max_result_number: 10,
            vector_separator: "|".to_string(),
            thread_num: 8,
            socket_thread_num: 8,
        }
    }
}

/// Loaded service settings and named `VectorIndex` map matching `SPTAG::Service::ServiceContext`.
pub struct ServiceContext {
    initialized: bool,
    settings: Arc<ServiceSettings>,
    index_map: BTreeMap<String, Arc<dyn VectorIndex>>,
}

impl ServiceContext {
    pub fn from_ini_file(config_file_path: impl AsRef<Path>) -> SptagResult<Self> {
        let path = config_file_path.as_ref();
        let mut ini = IniReader::new();
        ini.load_ini_file(path)?;
        let base_dir = path.parent();
        Self::from_ini_reader(&ini, base_dir)
    }

    pub fn from_ini_str(content: &str, base_dir: Option<&Path>) -> SptagResult<Self> {
        let mut ini = IniReader::new();
        ini.load_ini_str(content)?;
        Self::from_ini_reader(&ini, base_dir)
    }

    pub fn from_ini_reader(ini: &IniReader, base_dir: Option<&Path>) -> SptagResult<Self> {
        let listen_addr = ini.get_parameter("Service", "ListenAddr", "0.0.0.0".to_string());
        let listen_port = ini.get_parameter("Service", "ListenPort", "8000".to_string());
        let thread_num = ini.get_parameter("Service", "ThreadNumber", 8u32).max(1) as usize;
        let socket_thread_num =
            ini.get_parameter("Service", "SocketThreadNumber", 8u32).max(1) as usize;
        let default_max_result_number =
            ini.get_parameter("QueryConfig", "DefaultMaxResultNumber", 10 as SizeType);
        let vector_separator =
            ini.get_parameter("QueryConfig", "DefaultSeparator", "|".to_string());

        let settings = Arc::new(ServiceSettings {
            listen_addr,
            listen_port,
            default_max_result_number,
            vector_separator,
            thread_num,
            socket_thread_num,
        });

        let index_list_str = ini.get_parameter("Index", "List", String::new());
        let index_names = str_utils::split_string(&index_list_str, ",");
        let mut index_map: BTreeMap<String, Arc<dyn VectorIndex>> = BTreeMap::new();

        for raw_name in index_names {
            let index_name = raw_name.trim().to_string();
            if index_name.is_empty() {
                continue;
            }
            let section_name = format!("Index_{}", index_name);
            if !ini.does_parameter_exist(&section_name, "IndexFolder") {
                continue;
            }
            let folder_raw = ini.get_parameter(&section_name, "IndexFolder", String::new());
            if folder_raw.is_empty() {
                continue;
            }

            let folder_path = resolve_config_path(&folder_raw, base_dir);
            match crate::Core::SPANN::load_any_index(&folder_path) {
                Ok(vector_index) => {
                    for (param_key, param_val) in ini.get_parameters(&section_name) {
                        if !param_key.eq_ignore_ascii_case("indexfolder") {
                            let _ = vector_index.set_parameter(param_key, param_val, None);
                        }
                    }
                    index_map.insert(index_name, vector_index);
                }
                Err(err) => {
                    tracing::error!(index = %index_name, ?err, "Failed loading index");
                }
            }
        }

        Ok(Self {
            initialized: true,
            settings,
            index_map,
        })
    }

    pub fn from_parts(
        settings: ServiceSettings,
        index_map: BTreeMap<String, Arc<dyn VectorIndex>>,
    ) -> Self {
        Self {
            initialized: true,
            settings: Arc::new(settings),
            index_map,
        }
    }

    #[inline]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    #[inline]
    pub fn service_settings(&self) -> &Arc<ServiceSettings> {
        &self.settings
    }

    #[inline]
    pub fn index_map(&self) -> &BTreeMap<String, Arc<dyn VectorIndex>> {
        &self.index_map
    }
}

pub(crate) fn resolve_config_path(raw: &str, base_dir: Option<&Path>) -> PathBuf {
    let candidate = PathBuf::from(raw);
    if candidate.is_absolute() || candidate.exists() {
        return candidate;
    }
    if let Some(dir) = base_dir {
        let joined = dir.join(&candidate);
        if joined.exists() {
            return joined;
        }
    }
    candidate
}

/// Decodes padded or unpadded standard Base64 ASCII bytes.
pub fn decode_base64_flexible(raw: &str) -> SptagResult<Vec<u8>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let rem = trimmed.len() & 0x03;
    if rem == 0 {
        base64_decode_bytes(trimmed.as_bytes())
    } else if rem == 1 {
        Err(ErrorCode::FailedParseValue)
    } else {
        let mut padded = String::with_capacity(trimmed.len() + (4 - rem));
        padded.push_str(trimmed);
        for _ in 0..(4 - rem) {
            padded.push('=');
        }
        base64_decode_bytes(padded.as_bytes())
    }
}

/// Converts string tokens into raw vector bytes of `T`, matching `SPTAG::Service::ConvertVectorFromString`.
pub fn convert_vector_from_strings<T: VectorElement + StringConvert>(
    source: &[String],
) -> SptagResult<(Vec<u8>, DimensionType)> {
    let dim = source.len() as DimensionType;
    let mut typed = Vec::with_capacity(source.len());
    for elem_str in source {
        let Some(val) = convert::convert_string_to::<T>(elem_str) else {
            return Err(ErrorCode::Fail);
        };
        typed.push(val);
    }
    Ok((vector_elements_to_bytes(&typed), dim))
}

/// Converts string tokens into raw vector bytes for a runtime `VectorValueType`.
pub fn convert_vector_by_type(
    source: &[String],
    target_type: VectorValueType,
) -> SptagResult<(Vec<u8>, DimensionType)> {
    match target_type {
        VectorValueType::Int8 => convert_vector_from_strings::<i8>(source),
        VectorValueType::UInt8 => convert_vector_from_strings::<u8>(source),
        VectorValueType::Int16 => convert_vector_from_strings::<i16>(source),
        VectorValueType::Float => convert_vector_from_strings::<f32>(source),
        VectorValueType::Undefined => Err(ErrorCode::Fail),
    }
}

/// Text & Base64 query parser ported 1:1 from `SPTAG::Service::QueryParser` (`QueryParser.h/.cpp`).
///
/// Supports `$key:value` / `$key=value` options (option keys normalized to lowercase),
/// `#<base64>` binary vector payloads, and delimiter-separated scalar text vectors.
#[derive(Debug, Clone, Default)]
pub struct QueryParser {
    options: Vec<(String, String)>,
    vector_elements: Vec<String>,
    vector_base64: Option<String>,
}

impl QueryParser {
    pub const DEFAULT_VECTOR_SEPARATOR: &'static str = "|";

    pub fn new() -> Self {
        Self::default()
    }

    pub fn parse(&mut self, query: &str, vector_separator: Option<&str>) -> SptagResult<()> {
        let sep = vector_separator.unwrap_or(Self::DEFAULT_VECTOR_SEPARATOR);
        self.options.clear();
        self.vector_elements.clear();
        self.vector_base64 = None;

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum State {
            OptionNameBegin,
            OptionName,
            OptionValueBegin,
            OptionValue,
            Vector,
            VectorBase64,
            None,
        }

        let mut curr_state = State::None;
        let mut curr_opt_name = String::new();
        let mut curr_opt_val = String::new();
        let mut curr_vec_elem = String::new();
        let mut curr_b64 = String::new();
        let mut saw_vector_section = false;

        for ch in query.chars() {
            if ch.is_ascii_whitespace() {
                match curr_state {
                    State::OptionValueBegin | State::OptionValue => {
                        self.options.push((
                            std::mem::take(&mut curr_opt_name),
                            std::mem::take(&mut curr_opt_val),
                        ));
                    }
                    State::OptionName | State::OptionNameBegin => {
                        curr_opt_name.clear();
                    }
                    State::Vector => {
                        if !curr_vec_elem.is_empty() {
                            self.vector_elements
                                .push(std::mem::take(&mut curr_vec_elem));
                        }
                    }
                    State::VectorBase64 => {
                        self.vector_base64 = Some(std::mem::take(&mut curr_b64));
                    }
                    State::None => {}
                }
                curr_state = State::None;
                continue;
            }

            match curr_state {
                State::None => {
                    if ch == '$' {
                        curr_state = State::OptionNameBegin;
                        curr_opt_name.clear();
                        curr_opt_val.clear();
                    } else if ch == '#' {
                        curr_state = State::VectorBase64;
                        curr_b64.clear();
                    } else {
                        curr_state = State::Vector;
                        saw_vector_section = true;
                        curr_vec_elem.clear();
                        if !sep.contains(ch) {
                            curr_vec_elem.push(ch);
                        }
                    }
                }
                State::OptionNameBegin => {
                    curr_opt_name.push(ch.to_ascii_lowercase());
                    curr_state = State::OptionName;
                }
                State::OptionName => {
                    if ch == ':' || ch == '=' {
                        curr_state = State::OptionValueBegin;
                    } else {
                        curr_opt_name.push(ch.to_ascii_lowercase());
                    }
                }
                State::OptionValueBegin => {
                    curr_opt_val.push(ch);
                    curr_state = State::OptionValue;
                }
                State::OptionValue => {
                    curr_opt_val.push(ch);
                }
                State::Vector => {
                    if sep.contains(ch) {
                        if !curr_vec_elem.is_empty() {
                            self.vector_elements
                                .push(std::mem::take(&mut curr_vec_elem));
                        }
                    } else {
                        curr_vec_elem.push(ch);
                    }
                }
                State::VectorBase64 => {
                    curr_b64.push(ch);
                }
            }
        }

        match curr_state {
            State::OptionValueBegin | State::OptionValue => {
                self.options.push((curr_opt_name, curr_opt_val));
            }
            State::Vector => {
                if !curr_vec_elem.is_empty() {
                    self.vector_elements.push(curr_vec_elem);
                }
            }
            State::VectorBase64 => {
                self.vector_base64 = Some(curr_b64);
            }
            _ => {}
        }

        if saw_vector_section && self.vector_elements.is_empty() {
            return Err(ErrorCode::Fail);
        }

        Ok(())
    }

    #[inline]
    pub fn vector_elements(&self) -> &[String] {
        &self.vector_elements
    }

    #[inline]
    pub fn options(&self) -> &[(String, String)] {
        &self.options
    }

    #[inline]
    pub fn vector_base64(&self) -> Option<&str> {
        self.vector_base64.as_deref()
    }

    #[inline]
    pub fn vector_base64_length(&self) -> usize {
        self.vector_base64.as_ref().map_or(0, String::len)
    }
}

/// Per-query execution state matching `SPTAG::Service::SearchExecutionContext`.
pub struct SearchExecutionContext {
    settings: Arc<ServiceSettings>,
    query_parser: QueryParser,
    index_names: Vec<String>,
    vector: Vec<u8>,
    vector_dimension: DimensionType,
    results: Vec<IndexSearchResult>,
    input_value_type: VectorValueType,
    extract_metadata: bool,
    result_num: SizeType,
    binary_mode: bool,
}

impl SearchExecutionContext {
    pub fn new(settings: Arc<ServiceSettings>) -> Self {
        let default_k = settings.default_max_result_number;
        Self {
            settings,
            query_parser: QueryParser::new(),
            index_names: Vec::new(),
            vector: Vec::new(),
            vector_dimension: 0,
            results: Vec::new(),
            input_value_type: VectorValueType::Undefined,
            extract_metadata: false,
            result_num: default_k,
            binary_mode: false,
        }
    }

    pub fn parse_query(&mut self, query: &str) -> SptagResult<()> {
        self.binary_mode = false;
        let sep = self.settings.vector_separator.clone();
        self.query_parser.parse(query, Some(&sep))
    }

    pub fn apply_remote_query(&mut self, remote_query: &RemoteQuery) -> SptagResult<()> {
        match remote_query.query_type {
            QueryType::String => {
                self.parse_query(&remote_query.query_string)?;
                self.extract_option()?;
                Ok(())
            }
            QueryType::Binary => {
                self.binary_mode = true;
                self.vector = remote_query.vector_bytes.clone();
                self.input_value_type = remote_query.value_type;
                self.extract_metadata = remote_query.with_metadata;
                if remote_query.result_num > 0 {
                    self.result_num = remote_query.result_num;
                }
                self.index_names = remote_query.index_names.clone();
                for (k, v) in &remote_query.options {
                    self.apply_option_pair(k, v);
                }
                Ok(())
            }
        }
    }

    fn apply_option_pair(&mut self, key: &str, val: &str) {
        if str_utils::str_equal_ignore_case(key, "indexname") {
            for part in val.split(',') {
                if !part.is_empty() {
                    self.index_names.push(part.to_string());
                }
            }
        } else if str_utils::str_equal_ignore_case(key, "datatype") {
            if let Some(vt) = convert::convert_string_to::<VectorValueType>(val) {
                self.input_value_type = vt;
            }
        } else if str_utils::str_equal_ignore_case(key, "extractmetadata") {
            if let Some(flag) = convert::convert_string_to::<bool>(val) {
                self.extract_metadata = flag;
            }
        } else if str_utils::str_equal_ignore_case(key, "resultnum") {
            if let Some(n) = convert::convert_string_to::<SizeType>(val) {
                self.result_num = n;
            }
        }
    }

    pub fn extract_option(&mut self) -> SptagResult<()> {
        let pairs = self.query_parser.options().to_vec();
        for (key, val) in &pairs {
            self.apply_option_pair(key, val);
        }
        Ok(())
    }

    pub fn extract_vector(&mut self, target_type: VectorValueType) -> SptagResult<()> {
        let elem_size = target_type.element_size();
        if elem_size == 0 {
            return Err(ErrorCode::Fail);
        }

        if self.binary_mode {
            if self.input_value_type != VectorValueType::Undefined
                && self.input_value_type != target_type
            {
                return Err(ErrorCode::Fail);
            }
            if self.vector.is_empty() || self.vector.len() % elem_size != 0 {
                return Err(ErrorCode::Fail);
            }
            self.vector_dimension = (self.vector.len() / elem_size) as DimensionType;
            return Ok(());
        }

        if !self.query_parser.vector_elements().is_empty() {
            let (bytes, dim) =
                convert_vector_by_type(self.query_parser.vector_elements(), target_type)?;
            self.vector = bytes;
            self.vector_dimension = dim;
            return Ok(());
        }

        if let Some(b64) = self.query_parser.vector_base64() {
            if !b64.is_empty() {
                let decoded = decode_base64_flexible(b64).map_err(|_| ErrorCode::Fail)?;
                if decoded.len() % elem_size != 0 {
                    return Err(ErrorCode::Fail);
                }
                self.vector_dimension = (decoded.len() / elem_size) as DimensionType;
                self.vector = decoded;
                return Ok(());
            }
        }

        Err(ErrorCode::Fail)
    }

    pub fn add_results(&mut self, index_name: String, results: QueryResult) {
        self.results.push(IndexSearchResult::new(index_name, results));
    }

    #[inline]
    pub fn results(&self) -> &[IndexSearchResult] {
        &self.results
    }

    #[inline]
    pub fn take_results(&mut self) -> Vec<IndexSearchResult> {
        std::mem::take(&mut self.results)
    }

    #[inline]
    pub fn vector(&self) -> &[u8] {
        &self.vector
    }

    #[inline]
    pub fn vector_dimension(&self) -> DimensionType {
        self.vector_dimension
    }

    #[inline]
    pub fn selected_index_names(&self) -> &[String] {
        &self.index_names
    }

    #[inline]
    pub fn options(&self) -> &[(String, String)] {
        self.query_parser.options()
    }

    #[inline]
    pub fn result_num(&self) -> SizeType {
        self.result_num
    }

    #[inline]
    pub fn extract_metadata(&self) -> bool {
        self.extract_metadata
    }
}

/// Executes a query against selected/all indexes in a `ServiceContext`,
/// matching `SPTAG::Service::SearchExecutor` (`SearchExecutor.h/.cpp`).
pub struct SearchExecutor {
    remote_query: RemoteQuery,
    service_context: Arc<ServiceContext>,
}

impl SearchExecutor {
    pub fn new(query_string: impl Into<String>, service_context: Arc<ServiceContext>) -> Self {
        Self {
            remote_query: RemoteQuery::from_text(query_string),
            service_context,
        }
    }

    pub fn from_remote_query(
        remote_query: RemoteQuery,
        service_context: Arc<ServiceContext>,
    ) -> Self {
        Self {
            remote_query,
            service_context,
        }
    }

    pub fn execute(&self) -> SearchExecutionContext {
        let mut ctx = SearchExecutionContext::new(Arc::clone(self.service_context.service_settings()));
        if ctx.apply_remote_query(&self.remote_query).is_err() {
            return ctx;
        }

        let selected = self.select_indexes(ctx.selected_index_names());
        let Some((_, first_index)) = selected.first() else {
            return ctx;
        };

        let target_type = first_index.get_vector_value_type();
        if ctx.extract_vector(target_type).is_err() {
            return ctx;
        }

        let expected_dim = first_index.get_feature_dim();
        if ctx.vector_dimension() != expected_dim {
            return ctx;
        }

        let result_num = ctx.result_num().max(1) as usize;
        let with_meta = ctx.extract_metadata();
        let mut query = QueryResult::new(ctx.vector(), result_num, with_meta);

        for (index_name, vector_index) in selected {
            if vector_index.get_vector_value_type() != target_type
                || vector_index.get_feature_dim() != expected_dim
            {
                continue;
            }
            query.reset();
            if vector_index.search_index(&mut query, false).is_ok() {
                ctx.add_results(index_name, query.clone());
            }
        }

        ctx
    }

    fn select_indexes(&self, requested_names: &[String]) -> Vec<(String, Arc<dyn VectorIndex>)> {
        let index_map = self.service_context.index_map();
        if index_map.is_empty() {
            return Vec::new();
        }
        if requested_names.is_empty() {
            index_map
                .iter()
                .map(|(k, v)| (k.clone(), Arc::clone(v)))
                .collect()
        } else {
            let mut out = Vec::with_capacity(requested_names.len());
            for name in requested_names {
                if let Some(idx) = index_map.get(name) {
                    out.push((name.clone(), Arc::clone(idx)));
                }
            }
            out
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServeMode {
    Interactive,
    Socket,
}

/// CLI options for `sptag-server` matching `SerivceCmdOptions` in `SearchService.cpp`.
#[derive(Debug, Clone)]
pub struct ServiceCmdOptions {
    pub serve_mode: ServeMode,
    pub config_file: String,
    pub log_file: String,
}

impl Default for ServiceCmdOptions {
    fn default() -> Self {
        Self {
            serve_mode: ServeMode::Interactive,
            config_file: "AnnService.ini".to_string(),
            log_file: String::new(),
        }
    }
}

impl ServiceCmdOptions {
    pub fn parse_args<I, S>(args: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut opts = Self::default();
        let mut iter = args.into_iter();
        while let Some(arg_raw) = iter.next() {
            let arg = arg_raw.as_ref();
            match arg {
                "-m" | "--mode" => {
                    let val = iter
                        .next()
                        .ok_or_else(|| "Missing value for --mode".to_string())?;
                    let v = val.as_ref();
                    if v.eq_ignore_ascii_case("interactive") {
                        opts.serve_mode = ServeMode::Interactive;
                    } else if v.eq_ignore_ascii_case("socket") {
                        opts.serve_mode = ServeMode::Socket;
                    } else {
                        return Err(format!("Unsupported serve mode: {}", v));
                    }
                }
                "-c" | "--config" => {
                    let val = iter
                        .next()
                        .ok_or_else(|| "Missing value for --config".to_string())?;
                    opts.config_file = val.as_ref().to_string();
                }
                "-l" | "--log" => {
                    let val = iter
                        .next()
                        .ok_or_else(|| "Missing value for --log".to_string())?;
                    opts.log_file = val.as_ref().to_string();
                }
                "-h" | "--help" => {
                    return Err(
                        "Usage: sptag-server [-m interactive|socket] [-c AnnService.ini] [-l log]"
                            .to_string(),
                    );
                }
                other => {
                    return Err(format!("Unknown option: {}", other));
                }
            }
        }
        Ok(opts)
    }
}

/// Top-level ANN search server matching `SPTAG::Service::SearchService` (`SearchService.h/.cpp`).
pub struct SearchService {
    service_context: Option<Arc<ServiceContext>>,
    socket_server: Option<Arc<SocketServer>>,
    serve_mode: ServeMode,
    initialized: bool,
    shutdown_pair: Arc<(Mutex<bool>, Condvar)>,
    stopped: AtomicBool,
}

impl Default for SearchService {
    fn default() -> Self {
        Self::new()
    }
}

impl SearchService {
    pub fn new() -> Self {
        Self {
            service_context: None,
            socket_server: None,
            serve_mode: ServeMode::Socket,
            initialized: false,
            shutdown_pair: Arc::new((Mutex::new(false), Condvar::new())),
            stopped: AtomicBool::new(false),
        }
    }

    pub fn from_context(context: Arc<ServiceContext>) -> Self {
        let initialized = context.is_initialized();
        Self {
            service_context: Some(context),
            socket_server: None,
            serve_mode: ServeMode::Socket,
            initialized,
            shutdown_pair: Arc::new((Mutex::new(false), Condvar::new())),
            stopped: AtomicBool::new(false),
        }
    }

    pub fn from_config_file(path: impl AsRef<Path>) -> SptagResult<Self> {
        let ctx = Arc::new(ServiceContext::from_ini_file(path)?);
        Ok(Self::from_context(ctx))
    }

    pub fn initialize<I, S>(&mut self, args: I) -> bool
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let Ok(cmd) = ServiceCmdOptions::parse_args(args) else {
            return false;
        };
        self.serve_mode = cmd.serve_mode;
        match ServiceContext::from_ini_file(&cmd.config_file) {
            Ok(ctx) => {
                self.initialized = ctx.is_initialized();
                self.service_context = Some(Arc::new(ctx));
                self.initialized
            }
            Err(_) => {
                self.initialized = false;
                false
            }
        }
    }

    #[inline]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    #[inline]
    pub fn context(&self) -> Option<&Arc<ServiceContext>> {
        self.service_context.as_ref()
    }

    #[inline]
    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.socket_server.as_ref().map(|s| s.local_addr())
    }

    #[inline]
    pub fn bound_port(&self) -> Option<u16> {
        self.socket_server.as_ref().map(|s| s.bound_port())
    }

    /// Starts listening on the configured TCP endpoint in background socket mode and returns the bound `SocketAddr`.
    pub fn start_listen(&mut self) -> SptagResult<SocketAddr> {
        if !self.initialized {
            return Err(ErrorCode::Fail);
        }
        if let Some(existing) = &self.socket_server {
            return Ok(existing.local_addr());
        }

        let context = Arc::clone(self.service_context.as_ref().ok_or(ErrorCode::Fail)?);
        let settings = context.service_settings();
        let max_workers = settings.thread_num.max(1);
        let worker_sem = Arc::new(Semaphore::new(max_workers));

        let server_slot: Arc<Mutex<Option<Arc<SocketServer>>>> = Arc::new(Mutex::new(None));
        let server_slot_handler = Arc::clone(&server_slot);
        let ctx_for_handler = Arc::clone(&context);

        let mut handler_map = PacketHandlerMap::new();
        let search_handler: PacketHandler = Arc::new(move |local_cid: ConnectionID, mut packet: Packet| {
            let Some(srv) = server_slot_handler.lock().clone() else {
                return;
            };
            if packet.header.connection_id == INVALID_CONNECTION_ID {
                packet.header.connection_id = local_cid;
            }
            let reply_cid = packet.header.connection_id;
            let resource_id = packet.header.resource_id;

            if packet.header.body_length == 0 || packet.body.is_empty() {
                let fail_pkt = Packet::empty(
                    PacketType::SearchResponse,
                    PacketProcessStatus::Failed,
                    reply_cid,
                    resource_id,
                );
                srv.send_packet(reply_cid, fail_pkt, None);
                return;
            }

            let Ok(remote_query) = RemoteQuery::from_bytes(&packet.body) else {
                let fail_pkt = Packet::empty(
                    PacketType::SearchResponse,
                    PacketProcessStatus::Failed,
                    reply_cid,
                    resource_id,
                );
                srv.send_packet(reply_cid, fail_pkt, None);
                return;
            };

            let sem = Arc::clone(&worker_sem);
            let ctx = Arc::clone(&ctx_for_handler);
            let handle = srv.runtime_handle().clone();
            let srv_for_task = Arc::clone(&srv);

            handle.spawn(async move {
                let Ok(_permit) = sem.acquire_owned().await else {
                    return;
                };
                let join_res = tokio::task::spawn_blocking(move || {
                    let executor = SearchExecutor::from_remote_query(remote_query, ctx);
                    let mut exec_ctx = executor.execute();
                    let mut remote_result = RemoteSearchResult::new(ResultStatus::Success);
                    remote_result.all_index_results = exec_ctx.take_results();
                    remote_result.to_bytes()
                })
                .await;

                match join_res {
                    Ok(Ok(body_bytes)) => {
                        let resp_header = crate::Socket::packet::PacketHeader::new(
                            PacketType::SearchResponse,
                            PacketProcessStatus::Ok,
                            body_bytes.len() as u32,
                            reply_cid,
                            resource_id,
                        );
                        let resp = Packet::new(resp_header, body_bytes);
                        srv_for_task.send_packet(reply_cid, resp, None);
                    }
                    _ => {
                        let fail_pkt = Packet::empty(
                            PacketType::SearchResponse,
                            PacketProcessStatus::Failed,
                            reply_cid,
                            resource_id,
                        );
                        srv_for_task.send_packet(reply_cid, fail_pkt, None);
                    }
                }
            });
        });

        handler_map.insert(PacketType::SearchRequest, search_handler);

        let server = Arc::new(SocketServer::new(
            &settings.listen_addr,
            &settings.listen_port,
            Arc::new(handler_map),
            settings.socket_thread_num.max(1),
        )?);
        *server_slot.lock() = Some(Arc::clone(&server));
        let bound = server.local_addr();
        self.socket_server = Some(server);
        *self.shutdown_pair.0.lock() = false;
        self.stopped.store(false, Ordering::Release);
        Ok(bound)
    }

    pub fn execute_query(&self, query: &RemoteQuery) -> SptagResult<RemoteSearchResult> {
        let ctx = self.service_context.as_ref().ok_or(ErrorCode::Fail)?;
        let executor = SearchExecutor::from_remote_query(query.clone(), Arc::clone(ctx));
        let mut exec_ctx = executor.execute();
        let mut out = RemoteSearchResult::new(ResultStatus::Success);
        out.all_index_results = exec_ctx.take_results();
        Ok(out)
    }

    pub fn run(&mut self) -> SptagResult<()> {
        if !self.initialized {
            return Err(ErrorCode::Fail);
        }
        match self.serve_mode {
            ServeMode::Interactive => self.run_interactive(),
            ServeMode::Socket => {
                self.start_listen()?;
                let pair = Arc::clone(&self.shutdown_pair);
                {
                    let (lock, cvar) = &*pair;
                    let mut stopped = lock.lock();
                    while !*stopped {
                        cvar.wait(&mut stopped);
                    }
                }
                self.shutdown();
                Ok(())
            }
        }
    }

    pub fn run_interactive(&self) -> SptagResult<()> {
        let ctx = self.service_context.as_ref().ok_or(ErrorCode::Fail)?;
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        let mut line = String::new();
        loop {
            print!("Query: ");
            let _ = stdout.flush();
            line.clear();
            let n = stdin.lock().read_line(&mut line)?;
            if n == 0 {
                break;
            }
            let executor = SearchExecutor::new(line.trim_end(), Arc::clone(ctx));
            let exec_ctx = executor.execute();
            println!("Result:");
            for result in exec_ctx.results() {
                println!("Index: {}", result.index_name);
                for res in &result.results.results {
                    println!("------------------");
                    print!("DocIndex: {} Distance: {}", res.vid, res.dist);
                    if result.results.with_meta {
                        let meta_str = String::from_utf8_lossy(&res.meta);
                        print!(" MetaData: {}", meta_str);
                    }
                    println!();
                }
            }
        }
        Ok(())
    }

    pub fn shutdown(&mut self) {
        self.stopped.store(true, Ordering::Release);
        if let Some(srv) = self.socket_server.take() {
            srv.shutdown();
        }
        let (lock, cvar) = &*self.shutdown_pair;
        let mut flag = lock.lock();
        *flag = true;
        cvar.notify_all();
    }
}

impl Drop for SearchService {
    fn drop(&mut self) {
        self.shutdown();
    }
}
