//! The injection points on a Messages request. Python's
//! `AnthropicCacheControlHook.apply_to_anthropic_messages_request`.
//!
//! [`inject`] is three steps over plain data. [`Census`] counts the breakpoints the request
//! already carries and finds where each message can take one, [`plan`] decides which points
//! are placed, and the request is rebuilt with them.
//!
//! - The provider accepts [`LIMIT`] breakpoints a request. The caller's own count first, on
//!   tools and the top-level `cache_control` as well, and a point is placed only while a slot
//!   is left. A caller's breakpoint is never moved or removed
//! - The system point goes on the last system block, and only when no system block is marked
//! - A message point goes on the last block of its message that takes a breakpoint, and only
//!   when the message carries none. Points are placed in the order the config lists them
//! - Every message's text content becomes one text block, placed on or not, as Python sends it
//!
//! A part the provider refuses is left as sent, neither counted nor placed on: a message or
//! system prompt that does not parse, a message-level `cache_control`, a `prompt_cache_breakpoint`
//! and a chat-shaped tool.

use litellm_llms_types::{
    formats::messages::{
        CacheControl, ContentBlock, ContentBlockType, Message, MessageContent,
        MessagesOptionalParams, MessagesRequest, MessagesTool, SystemPrompt,
    },
    recognized::Recognized,
};
use serde::Deserialize;

use litellm_core_utils::decline::Decline;
use litellm_router_types::{CacheControlInjectionPoint, CacheControlInjectionPoints};

/// "A maximum of 4 blocks with cache_control may be provided."
const LIMIT: usize = 4;
const SYSTEM: &str = "system";

/// The injection points of one deployment that the Messages route places itself.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CachePoints {
    system: Option<CacheControl>,
    messages: Vec<MessagePoint>,
}

#[derive(Clone, Debug, PartialEq)]
struct MessagePoint {
    at: At,
    control: CacheControl,
}

#[derive(Clone, Debug, PartialEq)]
enum At {
    /// One message, counted from the end when negative.
    Index(i64),
    /// Every message of a role.
    Role(String),
}

enum Placement {
    System(CacheControl),
    Message(MessagePoint),
}

const UNSUPPORTED: Decline = Decline::new("unsupported cache_control_injection_points");

impl CachePoints {
    pub fn from_setting(setting: Option<&CacheControlInjectionPoints>) -> Result<Self, Decline> {
        let Some(setting) = setting else {
            return Ok(Self::default());
        };
        let placements = setting
            .as_known()
            .ok_or(UNSUPPORTED)?
            .iter()
            .map(placement)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            system: placements.iter().find_map(|placement| match placement {
                Placement::System(control) => Some(control.clone()),
                Placement::Message(_) => None,
            }),
            messages: placements
                .into_iter()
                .filter_map(|placement| match placement {
                    Placement::Message(point) => Some(point),
                    Placement::System(_) => None,
                })
                .collect(),
        })
    }

    fn is_empty(&self) -> bool {
        self.system.is_none() && self.messages.is_empty()
    }
}

fn placement(point: &Recognized<CacheControlInjectionPoint>) -> Result<Placement, Decline> {
    match point.as_known().ok_or(UNSUPPORTED)? {
        CacheControlInjectionPoint::Message {
            role: Some(role),
            control,
            ..
        } if role == SYSTEM => Ok(Placement::System(control_or_default(control))),
        CacheControlInjectionPoint::Message {
            index: Some(index),
            control,
            ..
        } => Ok(Placement::Message(MessagePoint {
            at: At::Index(*index),
            control: control_or_default(control),
        })),
        CacheControlInjectionPoint::Message {
            role: Some(role),
            control,
            ..
        } => Ok(Placement::Message(MessagePoint {
            at: At::Role(role.clone()),
            control: control_or_default(control),
        })),
        _ => Err(UNSUPPORTED),
    }
}

/// `point.get("control") or {"type": "ephemeral"}`.
fn control_or_default(control: &Option<CacheControl>) -> CacheControl {
    control
        .clone()
        .filter(|control| *control != CacheControl::default())
        .unwrap_or_else(|| CacheControl {
            cache_type: Some("ephemeral".to_owned()),
            ..CacheControl::default()
        })
}

/// Where one message or the system prompt stands before any point is placed.
#[derive(Debug, Default, PartialEq)]
struct Seat<'a> {
    role: Option<&'a str>,
    /// The breakpoints it carries.
    marks: usize,
    /// The block a breakpoint goes on, once its text content is a block.
    last: Option<usize>,
}

struct Census<'a> {
    system: Seat<'a>,
    messages: Vec<Seat<'a>>,
    /// The caller's breakpoints outside the system prompt and the messages.
    outside: usize,
}

/// The breakpoint each seat is given, on the block it goes on.
#[derive(Debug, Default, PartialEq)]
struct Plan {
    system: Option<(usize, CacheControl)>,
    messages: Vec<Option<(usize, CacheControl)>>,
}

fn block_is_marked(block: &ContentBlock) -> bool {
    matches!(block.cache_control, Some(Recognized::Known(_)))
}

fn block_takes_a_breakpoint(block: &ContentBlock) -> bool {
    !matches!(
        block.known_type(),
        Some(ContentBlockType::Thinking | ContentBlockType::RedactedThinking)
    )
}

impl<'a> Seat<'a> {
    fn of_message(message: &'a Recognized<Message>) -> Self {
        let Recognized::Known(message) = message else {
            return Self::default();
        };
        let role = Some(message.role.as_str());
        match &message.content {
            MessageContent::Text(_) => Self {
                role,
                marks: 0,
                last: Some(0),
            },
            MessageContent::Blocks(blocks) => Self {
                role,
                marks: blocks.iter().filter(|block| block_is_marked(block)).count(),
                last: blocks.iter().rposition(block_takes_a_breakpoint),
            },
        }
    }

    /// The last system block takes the breakpoint whatever its type.
    fn of_system(system: Option<&Recognized<SystemPrompt>>) -> Self {
        match system {
            Some(Recognized::Known(SystemPrompt::Text(_))) => Self {
                last: Some(0),
                ..Self::default()
            },
            Some(Recognized::Known(SystemPrompt::Blocks(blocks))) => Self {
                marks: blocks.iter().filter(|block| block_is_marked(block)).count(),
                last: blocks.len().checked_sub(1),
                ..Self::default()
            },
            _ => Self::default(),
        }
    }
}

/// The one field of a tool the census reads.
#[derive(Deserialize)]
struct ToolBreakpoint {
    cache_control: Option<CacheControl>,
}

fn tool_is_marked(tool: &Recognized<MessagesTool>) -> bool {
    let read = match tool {
        Recognized::Known(
            MessagesTool::Advisor { extra }
            | MessagesTool::ToolSearchRegex { extra }
            | MessagesTool::ToolSearchBm25 { extra },
        ) => ToolBreakpoint::deserialize(extra),
        Recognized::Unrecognized(tool) => ToolBreakpoint::deserialize(tool),
    };
    read.is_ok_and(|tool| tool.cache_control.is_some())
}

impl<'a> Census<'a> {
    fn of(request: &'a MessagesRequest) -> Self {
        let params = &request.params;
        let automatic = matches!(params.cache_control, Some(Recognized::Known(_)));
        Self {
            system: Seat::of_system(params.system.as_ref()),
            messages: request.messages.iter().map(Seat::of_message).collect(),
            outside: usize::from(automatic)
                + params
                    .tools
                    .iter()
                    .flatten()
                    .filter(|tool| tool_is_marked(tool))
                    .count(),
        }
    }
}

#[derive(Clone, Copy)]
enum Target {
    System,
    Message(usize),
}

impl At {
    fn targets<'a>(&'a self, messages: &'a [Seat<'_>]) -> impl Iterator<Item = usize> + 'a {
        let len = messages.len();
        let range = match self {
            Self::Role(_) => 0..len,
            Self::Index(index) => {
                let offset = if *index < 0 {
                    usize::try_from(index.unsigned_abs())
                        .ok()
                        .and_then(|from_end| len.checked_sub(from_end))
                } else {
                    usize::try_from(*index).ok()
                };
                offset.filter(|&i| i < len).map_or(0..0, |i| i..i + 1)
            }
        };
        range.filter(|&i| match self {
            Self::Role(role) => messages[i].role == Some(role),
            Self::Index(_) => true,
        })
    }
}

impl Seat<'_> {
    fn available_block(&self) -> Option<usize> {
        self.last.filter(|_| self.marks == 0)
    }
}

fn plan(points: &CachePoints, census: &Census<'_>) -> Plan {
    let system = points
        .system
        .as_ref()
        .zip(census.system.available_block())
        .map(|(control, block)| (Target::System, block, control));
    let messages = points.messages.iter().flat_map(|point| {
        point.at.targets(&census.messages).filter_map(move |i| {
            Some((
                Target::Message(i),
                census.messages[i].available_block()?,
                &point.control,
            ))
        })
    });
    let marks = census.outside
        + census.system.marks
        + census.messages.iter().map(|seat| seat.marks).sum::<usize>();
    select_placements(
        system.into_iter().chain(messages),
        LIMIT.saturating_sub(marks),
        census.messages.len(),
    )
}

fn select_placements<'a>(
    mut candidates: impl Iterator<Item = (Target, usize, &'a CacheControl)>,
    budget: usize,
    message_count: usize,
) -> Plan {
    let mut plan = Plan {
        system: None,
        messages: vec![None; message_count],
    };
    let mut left = budget;
    while left > 0
        && let Some((target, block, control)) = candidates.next()
    {
        let slot = match target {
            Target::System => &mut plan.system,
            Target::Message(i) => &mut plan.messages[i],
        };
        if slot.is_none() {
            *slot = Some((block, control.clone()));
            left -= 1;
        }
    }
    plan
}

fn marked(block: ContentBlock, control: CacheControl) -> ContentBlock {
    ContentBlock {
        cache_control: Some(Recognized::Known(control)),
        ..block
    }
}

fn blocks_with(
    blocks: Vec<ContentBlock>,
    placed: Option<(usize, CacheControl)>,
) -> Vec<ContentBlock> {
    let Some((at, control)) = placed else {
        return blocks;
    };
    blocks
        .into_iter()
        .enumerate()
        .map(|(index, block)| match index == at {
            true => marked(block, control.clone()),
            false => block,
        })
        .collect()
}

fn message_with(
    message: Recognized<Message>,
    placed: Option<(usize, CacheControl)>,
) -> Recognized<Message> {
    let Recognized::Known(message) = message else {
        return message;
    };
    Recognized::Known(Message {
        content: MessageContent::Blocks(blocks_with(
            match message.content {
                MessageContent::Text(text) => vec![ContentBlock::text(text)],
                MessageContent::Blocks(blocks) => blocks,
            },
            placed,
        )),
        ..message
    })
}

fn system_with(
    system: Recognized<SystemPrompt>,
    placed: Option<(usize, CacheControl)>,
) -> Recognized<SystemPrompt> {
    match (system, placed) {
        (Recognized::Known(system), Some(placed)) => {
            Recognized::Known(SystemPrompt::Blocks(blocks_with(
                match system {
                    SystemPrompt::Text(text) => vec![ContentBlock::text(text)],
                    SystemPrompt::Blocks(blocks) => blocks,
                },
                Some(placed),
            )))
        }
        (system, _) => system,
    }
}

/// `request` with the breakpoints of `points` it has room for.
pub fn inject(request: MessagesRequest, points: &CachePoints) -> MessagesRequest {
    if points.is_empty() {
        return request;
    }
    let Plan { system, messages } = plan(points, &Census::of(&request));
    MessagesRequest {
        messages: request
            .messages
            .into_iter()
            .zip(messages)
            .map(|(message, placed)| message_with(message, placed))
            .collect(),
        params: MessagesOptionalParams {
            system: request
                .params
                .system
                .map(|prompt| system_with(prompt, system)),
            ..request.params
        },
        ..request
    }
}

#[cfg(test)]
mod tests {
    use litellm_llms_types::formats::messages::MessagesRequest;
    use rstest::rstest;
    use serde::Deserialize;
    use serde_json::{Value, json};

    use super::{CachePoints, inject};

    fn points(written: Value) -> Option<CachePoints> {
        CachePoints::from_setting(Some(&serde_json::from_value(written).unwrap())).ok()
    }

    fn with_model(fields: Value) -> Value {
        let Value::Object(fields) = fields else {
            panic!("case fields are an object")
        };
        let mut body = json!({"model": "test-model", "max_tokens": 64});
        body.as_object_mut().unwrap().extend(fields);
        body
    }

    #[derive(Deserialize)]
    struct SharedCase {
        name: String,
        points: Value,
        request: Value,
        sent: Value,
    }

    #[derive(Deserialize)]
    struct SharedCases {
        cases: Vec<SharedCase>,
    }

    /// Each case is what Python's `maybe_inject_cache_control` sends for the same points and
    /// request. `test_messages_points_match_the_rust_route` in
    /// `tests/unit/integrations/test_anthropic_cache_control_hook.py` reads the same file.
    #[rstest]
    fn a_request_is_sent_with_the_breakpoints_python_places() {
        let SharedCases { cases } = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/messages_cache_points.json"
        )))
        .unwrap();
        assert!(!cases.is_empty());

        let mismatched: Vec<(String, Value, Value)> = cases
            .into_iter()
            .filter_map(|case| {
                let request: MessagesRequest =
                    serde_json::from_value(with_model(case.request)).unwrap();
                let injected = inject(request, &points(case.points).unwrap());
                let sent = serde_json::to_value(injected).unwrap();
                let expected = with_model(case.sent);
                (sent != expected).then_some((case.name, sent, expected))
            })
            .collect();

        assert_eq!(mismatched, []);
    }

    /// Anthropic refuses each of these requests (checked 2026-12-02), so the route places no
    /// breakpoint on the refused part and counts none of the caller's there.
    #[rstest]
    #[case::message_level_mark(
        json!({"system": "s", "messages": [{"role": "user", "content": "hi", "cache_control": {"type": "ephemeral"}}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "5m"}}], "cache_control": {"type": "ephemeral"}}]}),
    )]
    #[case::unparsed_message(
        json!({"system": "s", "messages": [{"role": "user", "content": "1"}, {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": "x"}, {"type": "text", "text": "b"}]}, {"role": "user", "content": [{"type": "text", "text": 5}, {"type": "text", "text": "last"}]}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1"}]}, {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": "x"}, {"type": "text", "text": "b"}]}, {"role": "user", "content": [{"type": "text", "text": 5}, {"type": "text", "text": "last"}]}]}),
    )]
    #[case::unparsed_system(
        json!({"system": [{"type": "text", "text": 5}, {"type": "text", "text": "b"}], "messages": [{"role": "user", "content": "1"}]}),
        json!({"system": [{"type": "text", "text": 5}, {"type": "text", "text": "b"}], "messages": [{"role": "user", "content": [{"type": "text", "text": "1", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::chat_shaped_tool_marks(
        json!({"system": "s", "tools": [{"type": "function", "function": {"name": "a", "parameters": {}, "cache_control": {"type": "ephemeral"}}}, {"type": "function", "function": {"name": "b", "parameters": {}, "cache_control": {"type": "ephemeral"}}}, {"type": "function", "function": {"name": "c", "parameters": {}, "cache_control": {"type": "ephemeral"}}}], "messages": [{"role": "user", "content": "q"}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "tools": [{"type": "function", "function": {"name": "a", "parameters": {}, "cache_control": {"type": "ephemeral"}}}, {"type": "function", "function": {"name": "b", "parameters": {}, "cache_control": {"type": "ephemeral"}}}, {"type": "function", "function": {"name": "c", "parameters": {}, "cache_control": {"type": "ephemeral"}}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    #[case::prompt_cache_breakpoint_marks(
        json!({"system": "s", "messages": [{"role": "user", "content": [{"type": "text", "text": "a", "prompt_cache_breakpoint": {"mode": "explicit"}}, {"type": "text", "text": "q"}]}]}),
        json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}], "messages": [{"role": "user", "content": [{"type": "text", "text": "a", "prompt_cache_breakpoint": {"mode": "explicit"}}, {"type": "text", "text": "q", "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]}),
    )]
    fn parts_the_provider_refuses_are_neither_counted_nor_marked(
        #[case] request: Value,
        #[case] sent: Value,
    ) {
        let request: MessagesRequest = serde_json::from_value(with_model(request)).unwrap();

        let injected = inject(request, &points(json!([{"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "1h"}}, {"location": "message", "index": -1, "control": {"type": "ephemeral", "ttl": "5m"}}])).unwrap());

        assert_eq!(serde_json::to_value(injected).unwrap(), with_model(sent));
    }

    #[rstest]
    fn no_points_leave_the_request_as_sent() {
        let sent =
            with_model(json!({"system": "s", "messages": [{"role": "user", "content": "hi"}]}));
        let request: MessagesRequest = serde_json::from_value(sent.clone()).unwrap();

        let injected = inject(request, &points(json!([])).unwrap());

        assert_eq!(serde_json::to_value(injected).unwrap(), sent);
    }

    #[rstest]
    #[case::a_tool_config_point(json!([{"location": "message", "role": "system"}, {"location": "tool_config"}]))]
    #[case::a_point_that_names_no_target(json!([{"location": "message"}]))]
    #[case::an_index_written_as_text(json!([{"location": "message", "index": "-1"}]))]
    #[case::an_entry_that_is_no_point(json!(["message"]))]
    #[case::a_value_that_is_no_list(json!({"location": "message", "role": "system"}))]
    fn points_the_route_does_not_place_are_not_served(#[case] written: Value) {
        assert_eq!(points(written), None);
    }
}
