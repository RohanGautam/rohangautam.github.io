# Rohan's blog

Personal blog built with [Eleventy](https://www.11ty.dev/) (now [Build Awesome](https://build.awesome.me/)), based on the Eleventy base blog. Deployed to GitHub Pages.

## Requirements

- Node.js 22 or newer (CI runs Node 24 LTS)
- Yarn 1.22.x, pinned via `packageManager` (`corepack enable`, or use `npx yarn@1.22.22`)

## Commands

- `yarn start` — development server with live reload
- `yarn build` — production build into `_site/`
- `yarn format` — format files with Prettier
- `yarn format:check` — verify formatting (run in CI)

## Content notes

- Posts live in `content/blog/`. Frontmatter supports `title`, `description`, and `tags`.
- Theme uses Solarized light and dark palettes (contrast-adjusted text and links), follows the system preference by default and remembers an explicit choice from the nav toggle in `localStorage`.
- Math uses `$...$` via `@vscode/markdown-it-katex`; the KaTeX stylesheet and fonts are self-hosted and only linked on pages that contain math.
- Images: `{% image "./file.png", "alt text" %}` (pass `true` as the third argument to render a `<figcaption>`).
- Video: `{% video "name", "alt text", width, height, true %}`; expects `public/videos/name.mp4`, `name.webm`, and `name-poster.webp`.

## Deployment

[`.github/workflows/build_ghpages.yml`](.github/workflows/build_ghpages.yml) installs with `--frozen-lockfile`, checks formatting and builds on pull requests, and deploys to GitHub Pages on pushes to `main`.

## Decisions

Architecture decisions are recorded in [`docs/adr/`](docs/adr/). To start the dev server locally, run `yarn start`.
