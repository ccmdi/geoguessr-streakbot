use poise::CreateReply;
use poise::serenity_prelude::{Colour, CreateAttachment, CreateEmbed, CreateMessage, ReactionType};

use crate::data::Context;

/// Sends a reply, or with no context builds one: `say!(ctx, red "text {x}")`, `say!(ctx, gold "title" =>
/// "description {n}")`, `say!(ctx, "plain text")`, or `say!(ctx, message)` for anything that is a [`Message`]. Without
/// `ctx` a colored form is a [`CreateEmbed`] to build on and a plain one a `String`.
macro_rules! say {
    (@color blue) => { $crate::reply::Color::Blue };
    (@color red) => { $crate::reply::Color::Red };
    (@color green) => { $crate::reply::Color::Green };
    (@color gold) => { $crate::reply::Color::Gold };
    (@color dark_gold) => { $crate::reply::Color::DarkGold };
    (@color light_grey) => { $crate::reply::Color::LightGrey };
    (@color purple) => { $crate::reply::Color::Purple };
    ($ctx:ident, $color:ident $first:literal $($rest:tt)*) => {
        say!($ctx, say!($color $first $($rest)*))
    };
    ($ctx:ident, $text:literal) => {
        say!($ctx, format!($text))
    };
    ($ctx:ident, $message:expr) => {
        $ctx.send(::poise::CreateReply::from($crate::reply::Message::from($message))).await?
    };
    ($color:ident $title:literal => $description:literal) => {
        say!(@color $color).embed().title(format!($title)).description(format!($description))
    };
    ($color:ident $description:literal) => {
        say!(@color $color).embed().description(format!($description))
    };
    ($text:literal) => {
        format!($text)
    };
}

pub(crate) use say;

/// One message the bot sends: text, an embed, a file, text above a file, or an embed showing its attached image.
#[derive(Debug)]
pub enum Message {
    Text(String),
    Embed(CreateEmbed),
    File(CreateAttachment),
    Pictured(CreateEmbed, CreateAttachment),
}

impl From<String> for Message {
    fn from(text: String) -> Message {
        Message::Text(text)
    }
}

impl From<&str> for Message {
    fn from(text: &str) -> Message {
        Message::Text(text.to_owned())
    }
}

impl From<CreateEmbed> for Message {
    fn from(embed: CreateEmbed) -> Message {
        Message::Embed(embed)
    }
}

impl From<CreateAttachment> for Message {
    fn from(file: CreateAttachment) -> Message {
        Message::File(file)
    }
}

impl From<Message> for CreateReply {
    fn from(message: Message) -> CreateReply {
        let reply = CreateReply::default();
        match message {
            Message::Text(text) => reply.content(text),
            Message::Embed(embed) => reply.embed(embed),
            Message::File(file) => reply.attachment(file),
            Message::Pictured(embed, file) => reply
                .embed(embed.image(format!("attachment://{}", file.filename)))
                .attachment(file),
        }
    }
}

impl From<Message> for CreateMessage {
    fn from(message: Message) -> CreateMessage {
        let create = CreateMessage::new();
        match message {
            Message::Text(text) => create.content(text),
            Message::Embed(embed) => create.embed(embed),
            Message::File(file) => create.add_file(file),
            Message::Pictured(embed, file) => create
                .embed(embed.image(format!("attachment://{}", file.filename)))
                .add_file(file),
        }
    }
}

/// The colors embeds are drawn in.
#[derive(Clone, Copy, Debug)]
pub enum Color {
    Blue,
    Red,
    Green,
    Gold,
    DarkGold,
    LightGrey,
    Purple,
}

impl From<Color> for Colour {
    fn from(color: Color) -> Colour {
        Colour(match color {
            Color::Blue => 0x3498DB,
            Color::Red => 0xE74C3C,
            Color::Green => 0x2ECC71,
            Color::Gold => 0xF1C40F,
            Color::DarkGold => 0xC27C0E,
            Color::LightGrey => 0x979C9F,
            Color::Purple => 0x9B59B6,
        })
    }
}

impl Color {
    pub fn embed(self) -> CreateEmbed {
        CreateEmbed::new().colour(self)
    }
}

/// The reactions the bot answers with instead of a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reaction {
    Stop,
    Cross,
    Check,
    Lock,
    Hourglass,
}

impl From<Reaction> for ReactionType {
    fn from(reaction: Reaction) -> ReactionType {
        let emoji = match reaction {
            Reaction::Stop => "🛑",
            Reaction::Cross => "❌",
            Reaction::Check => "✅",
            Reaction::Lock => "🔒",
            Reaction::Hourglass => "⏳",
        };
        ReactionType::Unicode(emoji.to_owned())
    }
}

impl Reaction {
    /// Reacts on the message that invoked the command.
    pub async fn on(self, ctx: Context<'_>) {
        let poise::Context::Prefix(prefix) = ctx else { return };
        if let Err(error) = prefix.msg.react(ctx, self).await {
            tracing::warn!("Failed to react: {error}");
        }
    }
}
