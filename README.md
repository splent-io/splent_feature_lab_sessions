# splent_feature_lab_sessions

The `lab_sessions` feature of a [SPLENT](https://splent.io) product line.

A SPLENT feature is a Python package that a product composes with others:
its models, routes, services, templates and hooks are registered when the
product starts. What this feature provides and requires is listed in the
`[tool.splent.contract]` section of `pyproject.toml`, which
`splent feature:contract --write` keeps in sync with the source.

## What other features can add

- **Folders in a session**: `register_shared_folders(source)` (services.py)
  mounts folders read only in `~/groups`.
- **A helper in the lab**: `register_lab_helper(name, wanted, record, state)`
  (services.py) runs a program in a session's lab, as its owner, while
  `wanted(r)` says so. The program is a module the feature ships for the
  machines' agent (`agent/<name>.py`, installed in
  `/opt/spark-sessions/helpers/` as root's; the agent's header says what it
  gives). What the agent says of it reaches `record`, and `state` puts it in
  the session page's live state (`helpers[name]`), which the page sends to
  the document in a `lab-session-state` event.
- **How to connect from a program**: the template slot
  `lab_sessions.session.connect`, inside the session page's «From your
  computer», gets the booking and the session's state. With something in
  it, it takes the place of the generic words; the address and its Copy
  button stay below.

## Use it in a product

```bash
splent feature:add splent_feature_lab_sessions
```

## Develop

```bash
splent feature:test splent_feature_lab_sessions
splent feature:contract splent_feature_lab_sessions
```

## Release

```bash
splent feature:release splent_feature_lab_sessions --dry-run --bump patch
splent feature:release splent_feature_lab_sessions
```

The first command rehearses the release and changes nothing. The second
publishes it to the git forge and to PyPI, and a PyPI version is permanent.
