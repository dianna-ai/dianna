# Changelog fragments

Every pull request adds a file here that says what changed, for the changelog.
At release time, `towncrier build` compiles these files into `CHANGELOG.md` and
deletes them. A CI check (`towncrier check`) fails pull requests without one.

## File name

`<issue>.<type>.md`, where `<issue>` is the number of the issue (or pull request)
the change belongs to, and `<type>` is one of:

| type | for |
|---|---|
| `breaking` | changes that break existing user code; say what users have to change |
| `added` | new features |
| `changed` | changed behaviour that does not break code |
| `fixed` | bug fixes |
| `performance` | speed or memory improvements |
| `internal` | no effect for users: CI, tests, refactoring, development docs |

Several entries for the same issue and type get a counter: `950.fixed.1.md`,
`950.fixed.2.md`. A change without an issue gets a name starting with `+`, such
as `+update-ci-cache.internal.md`.

## Content

- Write for users of DIANNA, not for its developers: what can they do now, or
  what do they have to change? One or two sentences is usually enough.
- Write in Markdown, without a leading `-` and without indenting following lines.
  The issue link is added automatically.
- An `internal` fragment can be empty: only its issue number is listed.

For example, `changes/925.added.md`:

```markdown
`KERNELSHAPImage` accepts a model function, not only an ONNX file.
```

To preview the changelog with all fragments: `towncrier build --draft --version next`.
