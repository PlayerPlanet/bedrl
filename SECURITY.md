# Security Policy

## Supported versions

bedrl is pre-alpha. Security fixes are made for the latest release only.

## What counts as a vulnerability here

bedrl environments are used to grade agents, so beyond the usual (code execution through a spec
file, for example a way around the expression whitelist) we treat as security issues:

- a way to recover the hidden state (θ*, the true hypothesis, evaluation designs) of a salted
  task from what an agent can see;
- a way to exceed the experiment budget, submit twice, or read the grader's output from inside
  a deployed task.

A way to score well without the information, on unsalted local tasks, is an ordinary bug: open
an issue.

## Reporting a vulnerability

Please **do not** report vulnerabilities in public issues, pull requests or Discussions. Use
GitHub private vulnerability reporting: the
[Security tab](https://github.com/PlayerPlanet/bedrl/security) of the repository, then
**Report a vulnerability**. Include the affected version, the impact, and steps or a spec file
that reproduce it.

## What to expect

bedrl is maintained by a small team, so response times are best effort: an acknowledgement
within about 7 days, an initial assessment within about 14 days, and a fix as soon as
reasonably possible. Fixed issues are disclosed in the changelog, crediting the reporter unless
they prefer otherwise.
