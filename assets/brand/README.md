# LinearSpan brand assets

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="dark/banner.svg">
  <img src="light/banner.svg" width="820" alt="LinearSpan — A basis you can count on.">
</picture>

The L, the folded S, and the dot on the i share the same slant. In *A basis you can count on*, a basis is both a set of vectors that spans a space without redundancy and a foundation for reliable computation.

## Pick an asset

Choose the theme by background color. The logo, signature, mark, and favicon have transparent backgrounds. The avatar has padding for a circular crop. SVG lettering is outlined, so the files need no external fonts.

| Use | Light background | Dark background | PNG dimensions |
| --- | --- | --- | --- |
| Logo | [SVG](light/logo.svg) · [PNG](light/logo.png) | [SVG](dark/logo.svg) · [PNG](dark/logo.png) | 1920 × 336 |
| Logo and slogan | [SVG](light/signature.svg) · [PNG](light/signature.png) | [SVG](dark/signature.svg) · [PNG](dark/signature.png) | 2192 × 544 |
| Standalone LS | [SVG](light/mark.svg) · [PNG](light/mark.png) | [SVG](dark/mark.svg) · [PNG](dark/mark.png) | 1024 × 1024 |
| Single ink | [SVG](light/monochrome.svg) | [SVG](dark/monochrome.svg) | Vector |
| Avatar | [SVG](light/avatar.svg) · [PNG](light/avatar.png) | [SVG](dark/avatar.svg) · [PNG](dark/avatar.png) | 1024 × 1024 |
| Favicon | [SVG](light/favicon.svg) · [PNG](light/favicon.png) | [SVG](dark/favicon.svg) · [PNG](dark/favicon.png) | 32 × 32 |
| Banner | [SVG](light/banner.svg) · [PNG](light/banner.png) | [SVG](dark/banner.svg) · [PNG](dark/banner.png) | 1920 × 648 |
| Social preview | [SVG](light/social.svg) · [PNG](light/social.png) | [SVG](dark/social.svg) · [PNG](dark/social.png) | 1280 × 640 |

The top-level [logo](logo.svg), [signature](signature.svg), [mark](mark.svg) and [favicon](favicon.svg) use `prefers-color-scheme`. Use the fixed themes when the background is known.

## Construction

The grid uses the basis (1, 0) and (3/8, 1) in Cartesian coordinates. The upper diagonal edge of the teal strip runs 32 units across and 24 down. Its length is 40. At eight drawing units per step, that gives the 3–4–5 triangle from the [crate-level example](../../crates/linearspan/src/lib.rs), `l2_norm(&[3.0, -4.0]) == 5.0`. The [construction drawing](construction.svg) shows the geometry. The favicon uses wider gaps for small screens.

| Theme | Ink | Blue | Teal | Background | Slogan |
| --- | --- | --- | --- | --- | --- |
| Light | `#12133A` | `#253DFA` | `#00BAAF` | `#FFFFFF` | `#46506A` |
| Dark | `#F2F4FF` | `#788FFF` | `#25E1CA` | `#0B0F22` | `#B9C1DA` |

The wordmark is custom lettering. The slogan uses outlined Adwaita Sans Medium.
