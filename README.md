# Hirokazu Ishida's website

https://hiroishida.github.io/

Edit `index.html` to update the content or the CSS in its `<style>` block.
Images and other shared assets are kept in `asset/`. The homepage needs no build
step. Run `uv run build_post.py` to generate both posts and reading notes from
Markdown, with a separate index for each.

## Reading Notes

See [reading_log/AGENTS.md](reading_log/AGENTS.md) for the writing guidelines.
The build skips this file when generating the notes and their index.

The homepage links to `reading_log/index.html`. Add a Markdown file to
`reading_log/` and run `uv run build_post.py` to refresh the list, newest first.
The note's `date` goes in the Date column. The Paper column shows the linked
`title` and the same `venue` line as the note header. Include the publication
year in `venue`, for example `ICLR (2018)` or `arXiv (2026)` for a preprint.

```text
---
title: Estimate, Don't Imitate: Reusing Differentiable State-Based Policies for Visuomotor Control
date: 2026-12-13
paper_authors: Denis Shcherba, Adrian Abel, Eckart Cobo-Briesewitz, Paul Mattes, Wojciech Samek, Marc Toussaint
venue: arXiv (2026)
arxiv: 2609.34018
---
```

Use `paper_authors` for the paper's authors and `author` for the person writing
the note. The `arxiv` field takes the identifier. To build the notes separately
in a staging directory, run
`uv run build_post.py --output-dir _site/reading_log reading_log/*.md`.

## Posts

Writing guidelines for new posts and revisions are in [AGENTS.md](AGENTS.md).

Edit a Markdown file such as `post/nvidia_gpu_internal.md`, then run:

```sh
python3 -m pip install Markdown==3.7 Pygments==2.18.0  # once; Python 3.8 or newer
python3 build_post.py
```

Or use `uv run build_post.py` to install the script's declared dependencies in an
isolated environment automatically.

By default, the script converts every `post/*.md` and writes HTML next to each
source: `post/nvidia_gpu_internal.md` becomes `post/nvidia_gpu_internal.html`.
It also generates `post/index.html`, listing titles and dates with links to all
posts, newest first. Both the article HTML and index HTML are ignored by Git; commit the
Markdown and Python source instead. To build just the posts in another directory:

```sh
python3 build_post.py --output-dir _site/post
```

You can also pass specific Markdown files, for example
`python3 build_post.py post/nvidia_gpu_internal.md`. In that case, the generated
index lists only those files. Run without filenames to rebuild the complete index.
`index.md` is reserved because `index.html` is generated automatically.

The single Python file contains the page template and CSS. Each Markdown file
starts with simple metadata (`title`, `date` in `YYYY-MM-DD` format, and optional
`author` and `description`). The `---` header uses Python-Markdown's `meta`
extension, not full YAML: write plain values without quotes.

Normal Markdown, tables, fenced code blocks, and raw HTML/SVG/JavaScript are
supported. Add a language name after the opening code fence (for example,
`python`) to enable syntax highlighting. CodeHilite and Pygments generate the
highlighted HTML during the Python build; no browser-side highlighter is needed.
Code without a language name stays unhighlighted.

Put scripts or custom diagrams directly in the Markdown, outside
code fences. Use `markdown="1"` on an HTML container to parse Markdown inside it.
Put shared assets in `asset/` and refer to them as `../asset/filename` from posts.

Write inline math as `\(...\)` and display math as `\[...\]`, without blank lines
within an equation. `nvidia_gpu_internal.md` wraps its display equation in a
`<div class="equation math-scroll">` for a border and horizontal scrolling.
MathJax loads from a CDN, so typesetting requires an internet connection.
The build itself does not fetch MathJax.

The article index is at `/post/`, and the GPU article is at
`/post/nvidia_gpu_internal.html`. Each article links back to the index.
The homepage does not link to the posts.

### Author notes and drafts

Articles can live in `post/` while they are still outlines or drafts. They appear
in the article index even if all body content is inside an ignored block;
`[WIP]` in a title does not exclude them from the build. Only when you want to
omit an entire draft from the default build, keep it outside `post/`, for example
in `drafts/`.

Keep unpublished diagrams in `drafts/asset/` too, and reference them as
`asset/filename.svg` from the draft. The Pages workflow does not copy `drafts/`
into its deployment artifact. Preview a draft locally with
`python3 build_post.py drafts/structural_distillation.md`; its HTML and index
are generated in `drafts/` and ignored by Git. To publish it later, move the
Markdown to `post/`, move its assets to `asset/`, and update the image paths to
`../asset/filename.svg`.

To retain follow-up ideas in an article's Markdown, put them after the metadata
inside an ignored block:

```markdown
<!-- build:ignore:start -->
## 次の記事にいれる

- 次回取り上げる問いと、調べる資料をここに残す。

<!-- build:ignore:end -->
```

Write each marker on its own line, without indentation. `build_post.py` removes
the entire block, including the markers, from generated HTML. It is not retained
as an HTML comment. Multiple blocks are allowed, but nesting, an unmatched end,
or a missing end stops the build. Markers inside fenced code blocks are literal
examples and are not processed. The Markdown source retains the notes.

Run the build checks with `python3 -m unittest discover -s tests`.

## Local preview

After building, open `post/index.html` directly in a browser, or serve this
directory (including the unchanged homepage):

```sh
python3 -m http.server 8000
```

Then visit http://localhost:8000/reading_log/ or http://localhost:8000/post/.

## GitHub Pages

For the initial migration, set **Settings → Pages → Build and deployment →
Source → GitHub Actions**. Then push the workflow and sources to `master`.
`.github/workflows/pages.yml` builds the posts and notes using the same Python script and
deploys `_site/` on each push, or when run manually from the Actions tab.

The published artifact contains root HTML files, `.nojekyll`, `asset/`, and the
generated `post/*.html` and `reading_log/*.html` (including both indexes). Markdown sources and local files
are not published.
The workflow uploads the HTML artifact directly; it does not commit HTML back
to the repository. `_site/` is ignored by Git as well.

Keep `googlebce8ba87f93e52e5.html` at the repository root, with its name and
contents unchanged, to preserve Google's site ownership verification URL.
