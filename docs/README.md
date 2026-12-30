# Pithos website

The English landing page is published automatically by GitHub Pages from
`main` / `docs`. This is a static site: no Node.js build or server is required.
`.nojekyll` makes Pages serve the HTML, CSS, JavaScript, fonts, and images directly.

- `index.html`: the landing page: the supported models first (a card each: lab, speed on the reference
  laptop, size, RAM, download command), then getting started, the interfaces, the engine and the FAQ.
  When a model is added, add its card (data as in `../models.tsv` and the README's benchmarks).
- `site.css`: its look, the terminal style of the project's cards: black with a faint grid, IBM Plex
  Mono, Space Grotesk headings, the Pandora mark as a CSS mask; no JavaScript.
- `styles.css`, `theme-hack.css`, `engine.css`, `simple.css`: the Xbox page's stylesheets.
- `assets/`: original project graphics and self-hosted fonts with license files.
- `xbox.html`, `xbox.css`, `xbox.js`: the Pithos.X Server story page (linked as "Xbox" in the top navigation): the console as a server and as a voice assistant (Talk mode), with the voice pipeline lighting its stages in turn (still with reduced motion); it reuses the shared stylesheets and the screenshots `xbox-talk.png`, `xbox-tv.png` and `xbox-pandora-dark.png` from this folder.

Keep asset URLs relative so the site works at `/Pithos/`. When changing the public
hostname, also update the canonical URL and Open Graph URLs in `index.html`.

The existing documentation screenshots in this folder are retained for the main
project README. Model weights, binaries, credentials, and Sites hosting metadata
are not part of the website.

Local preview:

```sh
python -m http.server 8765 --directory docs
```

Open http://127.0.0.1:8765.
