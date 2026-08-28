//! OpenAI API 类型定义

use serde::{Deserialize, Serialize};

/// OpenAI 错误响应
#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

/// OpenAI 错误详情
#[derive(Debug, Serialize)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

impl ErrorResponse {
    pub fn new(error_type: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            error: ErrorDetail {
                message: message.into(),
                error_type: error_type.into(),
                param: None,
                code: None,
            },
        }
    }
}

/// Chat Completions 请求
#[derive(Debug, Deserialize)]
pub struct ChatCompletionsRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    pub max_tokens: Option<i32>,
    pub max_completion_tokens: Option<i32>,
    pub tools: Option<Vec<ChatToolDefinition>>,
    pub tool_choice: Option<serde_json::Value>,
    pub user: Option<String>,
    pub stream_options: Option<StreamOptions>,
    #[allow(dead_code)]
    pub reasoning_effort: Option<String>,
}

/// Responses 请求
#[derive(Debug, Deserialize)]
pub struct ResponsesRequest {
    pub model: String,
    #[serde(default)]
    pub input: Option<ResponseInput>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub stream: bool,
    pub max_output_tokens: Option<i32>,
    #[serde(default, deserialize_with = "deserialize_optional_response_tools")]
    pub tools: Option<Vec<ResponseToolDefinition>>,
    pub tool_choice: Option<serde_json::Value>,
    pub user: Option<String>,
    pub stream_options: Option<StreamOptions>,
}

/// Responses 输入
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ResponseInput {
    Text(String),
    Items(Vec<ResponseInputItem>),
    Item(ResponseInputItem),
}

/// Responses 输入项
#[derive(Debug, Clone, Deserialize)]
pub struct ResponseInputItem {
    #[serde(rename = "type", default)]
    pub item_type: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub content: Option<ResponseItemContent>,
    #[serde(default)]
    pub call_id: Option<String>,
    #[serde(default)]
    pub output: Option<ResponseOutputContent>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default, deserialize_with = "deserialize_optional_json_string")]
    pub arguments: Option<String>,
    #[serde(default)]
    pub input: Option<String>,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default, deserialize_with = "deserialize_optional_response_tools")]
    pub tools: Option<Vec<ResponseToolDefinition>>,
    #[serde(flatten)]
    pub extra: std::collections::HashMap<String, serde_json::Value>,
}

fn deserialize_optional_json_string<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(value.map(|value| match value {
        serde_json::Value::String(text) => text,
        other => other.to_string(),
    }))
}

/// Decode a Responses tool list while tolerating non-object metadata entries.
/// Responses Lite may carry hosted-tool descriptors alongside callable
/// functions, so a stray non-object entry must not reject the whole request.
fn deserialize_optional_response_tools<'de, D>(
    deserializer: D,
) -> Result<Option<Vec<ResponseToolDefinition>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let values = Option::<Vec<serde_json::Value>>::deserialize(deserializer)?;
    let Some(values) = values else {
        return Ok(None);
    };

    let mut tools = Vec::with_capacity(values.len());
    for value in values {
        if !value.is_object() {
            continue;
        }
        let tool = serde_json::from_value::<ResponseToolDefinition>(value)
            .map_err(serde::de::Error::custom)?;
        tools.push(tool);
    }

    Ok(Some(tools))
}

/// Responses 消息内容
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ResponseItemContent {
    Text(String),
    Parts(Vec<ResponseContentPart>),
    Json(serde_json::Value),
}

/// Responses 文本/图像内容块
#[derive(Debug, Clone, Deserialize)]
pub struct ResponseContentPart {
    #[serde(rename = "type", default)]
    pub part_type: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<ImageUrlField>,
    #[serde(default)]
    pub data: Option<String>,
    #[serde(default, rename = "mimeType", alias = "mime_type")]
    pub mime_type: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub detail: Option<String>,
    #[serde(default)]
    pub input_audio: Option<serde_json::Value>,
    #[serde(default)]
    pub audio_url: Option<String>,
    #[serde(default)]
    pub refusal: Option<String>,
    #[serde(default)]
    pub file_id: Option<String>,
    #[serde(default)]
    pub file_data: Option<String>,
    #[serde(default)]
    pub filename: Option<String>,
    #[serde(default)]
    pub encrypted_content: Option<String>,
}

/// Responses 工具输出
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ResponseOutputContent {
    Text(String),
    Parts(Vec<ResponseOutputPart>),
    Json(serde_json::Value),
}

/// Responses 工具输出块
#[derive(Debug, Clone, Deserialize)]
pub struct ResponseOutputPart {
    #[serde(rename = "type", default)]
    pub part_type: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<ImageUrlField>,
    #[serde(default)]
    pub data: Option<String>,
    #[serde(default, rename = "mimeType", alias = "mime_type")]
    pub mime_type: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub detail: Option<String>,
    #[serde(default)]
    pub input_audio: Option<serde_json::Value>,
    #[serde(default)]
    pub audio_url: Option<String>,
    #[serde(default)]
    pub refusal: Option<String>,
    #[serde(default)]
    pub file_id: Option<String>,
    #[serde(default)]
    pub file_data: Option<String>,
    #[serde(default)]
    pub filename: Option<String>,
    #[serde(default)]
    pub encrypted_content: Option<String>,
}

/// 流式选项
#[derive(Debug, Clone, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

/// 对话消息
#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub name: Option<String>,
}

/// 消息内容
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

/// 多模态内容块
#[derive(Debug, Clone, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub part_type: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<ImageUrlField>,
}

/// image_url 字段
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ImageUrlField {
    String(String),
    Object {
        url: String,
        #[serde(default)]
        #[allow(dead_code)]
        detail: Option<String>,
    },
}

impl ImageUrlField {
    pub fn url(&self) -> &str {
        match self {
            Self::String(url) => url,
            Self::Object { url, .. } => url,
        }
    }
}

/// Chat Completions 函数工具定义（function 字段嵌套）
#[derive(Debug, Clone, Deserialize)]
pub struct ChatToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionDefinition,
}

/// Responses 函数工具定义（name/description/parameters 位于顶层）
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ResponseToolDefinition {
    #[serde(rename = "type", default)]
    pub tool_type: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub parameters: serde_json::Value,
    #[serde(default)]
    #[allow(dead_code)]
    pub strict: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<ResponseToolDefinition>>,
    #[serde(default)]
    pub format: Option<serde_json::Value>,
}

/// 函数工具定义
#[derive(Debug, Clone, Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub parameters: serde_json::Value,
}

/// 工具调用
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ToolCallFunction,
}

/// 工具调用函数详情
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// 完整响应
#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
}

/// 非流式 choice
#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: i32,
    pub message: AssistantMessage,
    pub finish_reason: String,
}

/// 助手消息
#[derive(Debug, Serialize)]
pub struct AssistantMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

/// 流式响应块
#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// 流式 choice
#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: i32,
    pub delta: DeltaMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

/// 增量消息
#[derive(Debug, Default, Serialize)]
pub struct DeltaMessage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<DeltaToolCall>>,
}

/// 增量工具调用
#[derive(Debug, Serialize)]
pub struct DeltaToolCall {
    pub index: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub call_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<DeltaToolCallFunction>,
}

/// 增量函数调用内容
#[derive(Debug, Serialize)]
pub struct DeltaToolCallFunction {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

/// 用量
#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    pub prompt_tokens: i32,
    pub completion_tokens: i32,
    pub total_tokens: i32,
}
