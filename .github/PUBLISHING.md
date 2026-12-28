# Publishing Wald

## First release

1. Merge the package and [workflow](workflows/publish.yml) into `main`. GitHub
   [enables manual runs](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)
   once the workflow is on the default branch.
2. In [GitHub environments](https://github.com/TheodoreWolf/wald/settings/environments),
   create `pypi` and restrict deployments to the `main` branch.
3. Sign in to [PyPI Publishing](https://pypi.org/manage/account/publishing/)
   and add a **pending publisher** under GitHub with these exact values.

| Field | Value |
| --- | --- |
| PyPI project name | `wald-ml` |
| Owner | `TheodoreWolf` |
| Repository name | `wald` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

[Trusted Publishing](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
creates the project on the first publish. A pending publisher does not reserve
the name. No PyPI token is needed in GitHub.

## Release a version

1. Check `project.version` in `pyproject.toml` (`0.1.0` for the first release).
   For later releases, bump it and run `uv lock`. Merge both changes into `main`.
2. Run [Publish to PyPI](https://github.com/TheodoreWolf/wald/actions/workflows/publish.yml)
   on `main`. Leave the checkbox clear for a dry run. This builds the dashboard,
   checks the source archive and wheel, tests the installed wheel and saves
   both distributions as a GitHub artifact.
3. To release, run the workflow on `main` with **Publish the tested distributions
   to PyPI** checked. The upload job uses the files tested in that run.
   Verify the resulting [project page](https://pypi.org/project/wald-ml/).

## Local build

From a clean checkout with Node.js 24 and uv installed, build the dashboard
before packaging so it ships in both distributions.

```sh
npm --prefix frontend ci
npm --prefix frontend run build:python
uv build --no-sources
uvx --from twine==7.0.0 twine check --strict dist/*
```
