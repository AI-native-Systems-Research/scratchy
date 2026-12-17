//! The closed vocabularies the meters match in source text, each an enum of its words.
//!
//! A meter reads text, so each word has a spelling; [`vocab!`] states every word once and derives
//! the rest from that one statement: the enum, `ALL` (every word, once) and `text` (each word's
//! spelling, the one place the word is a string).

/// An enum of `Word => "spelling"` entries, with `ALL` and `text`.
macro_rules! vocab {
    ($(#[$doc:meta])* $vis:vis enum $name:ident { $($(#[$wdoc:meta])* $word:ident => $text:literal,)+ }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        $vis enum $name {
            $($(#[$wdoc])* $word,)+
        }

        impl $name {
            /// Every word, once.
            $vis const ALL: &'static [Self] = &[$(Self::$word,)+];

            /// The word as source spells it.
            $vis const fn text(self) -> &'static str {
                match self {
                    $(Self::$word => $text,)+
                }
            }
        }
    };
}

pub(crate) use vocab;
