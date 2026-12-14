---
status: accepted
date: 2026-12-14
---

# Stay on Eleventy (now Build Awesome) for the blog

In March 2026 Eleventy rebranded to Build Awesome and moved its docs and repository while keeping the `@11ty/eleventy` package name; an older 2023 post about returning to side-project status is still easy to find and makes the project look abandoned. In December 2026 we decided to stay with Eleventy and upgrade to stable 3.x rather than migrate to another static site generator. The project is actively maintained (3.1.8 stable, 4.0.0 alphas shipping, roughly 1.2M npm downloads per month and growing, funded through Font Awesome after a successful 2026 Kickstarter), and this site is a small Markdown and Nunjucks blog whose image pipeline already works; moving to Astro or Hugo would mean rewriting layouts and shortcodes for no reader-facing benefit. We accepted the single-maintainer risk and the churn of the rebrand, and will not adopt the v4 alpha until it ships stable.

## Considered Options

- **Migrate to Astro or Hugo**: rejected because the current output is fine and the rewrite cost is high for a nine-post blog.
- **Stay on Eleventy 2.x**: rejected because 2.x is unmaintained, runs on EOL Node versions in CI, and leaves abandoned third-party plugins in place.
