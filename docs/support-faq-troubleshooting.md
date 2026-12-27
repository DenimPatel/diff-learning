# Support FAQ and troubleshooting

This guide collects common questions and first checks for Diff Learning. It complements the README, CONTRIBUTING.md, and ROADMAP.md.

## Getting support

Search existing issues before opening a new one. Include the course module or file path, your browser or Python version where relevant, the command you ran, the expected result, and the actual result. For content errors, quote the short passage or equation that looks wrong and explain the correction you expect.

For contribution questions, read CONTRIBUTING.md and check ROADMAP.md so new work does not duplicate planned modules.

## FAQ

### What is Diff Learning?

Diff Learning is a course and site for learning diffusion models, with material organised under `course`, site files under `site`, and supporting scripts and tools in the repository.

### Where should new course material go?

Follow the existing structure in `course` and nearby module examples. Keep generated site output separate from source content unless CONTRIBUTING.md says otherwise.

### How do I run checks locally?

Install development requirements from `requirements-dev.txt`, then run the test and build commands documented in the README and CONTRIBUTING.md.

### Can I suggest a correction to an equation or explanation?

Yes. Open an issue or pull request with the file path, the current text, the proposed correction, and a reference or derivation that supports the change.

## Troubleshooting

### The site does not build

Confirm dependencies are installed, run the documented build command from the repository root, and read the first error. Check for broken links, missing assets, and Markdown or maths syntax errors in recently changed files.

### Maths does not render

Check delimiters, escaped characters, and whether the same notation renders in a nearby module. Include a small example that fails and the browser you used.

### Tests fail after a content change

Run the single failing test, check whether it expects a heading, link, or generated file that your change renamed, and update tests only when the new behaviour is intended.

### A link is broken

Confirm the target file exists, check case sensitivity in the path, and search the repository for the old path before opening a report.

### Local output differs from the published site

Pull the latest main branch, rebuild from a clean state, and note whether generated files in `site` are stale. Include the commit you tested.
