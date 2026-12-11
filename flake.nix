{
  description = "DIANNA - Deep Insight And Neural Network Analysis";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      # Linux only: LD_LIBRARY_PATH and the Nix-patched Playwright browsers
      # below are Linux-specific.
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems
        (system: f nixpkgs.legacyPackages.${system});
    in {
      devShells = forAllSystems (pkgs:
        let
          # dianna supports Python 3.11 to 3.14, but the `notebooks` extra pins
          # transformers<4.46, whose tokenizers (0.20.x) has no wheels for
          # Python 3.14. Move to pkgs.python3 once that pin is lifted.
          python = pkgs.python313;

          # Shared libraries that manylinux wheels (numpy, onnxruntime, torch,
          # tensorflow, opencv-python, ...) expect to find on a standard Linux
          # system. Provided here so the shell does not depend on the host
          # having nix-ld configured.
          wheelLibs = [
            pkgs.stdenv.cc.cc.lib # libstdc++, libgcc_s, libgomp
            pkgs.zlib
            pkgs.libGL # opencv-python
            pkgs.glib # opencv-python
          ];

          # Browsers patched for Nix. Browser builds are tied to Playwright's
          # major.minor version, so the Python `playwright` package is pinned
          # to the same major.minor in the shellHook.
          playwrightBrowsers = pkgs.playwright-driver.browsers;
          playwrightVersion = pkgs.lib.versions.majorMinor pkgs.playwright-driver.version;
        in {
          default = pkgs.mkShell {
            # pandoc is a program, not a Python package: the `pandoc` package in the
            # `docs` extra only wraps it. The docs build (nbsphinx) calls it.
            packages = [ pkgs.uv python pkgs.pandoc ];

            env = {
              SSL_CERT_FILE = "${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt";
              # uv's downloaded interpreters need nix-ld; the venv uses the Nix
              # Python instead (passed to `uv venv` below).
              UV_PYTHON_DOWNLOADS = "never";
              PLAYWRIGHT_BROWSERS_PATH = "${playwrightBrowsers}";
              PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS = "true";
            };

            shellHook = ''
              export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath wheelLibs}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

              # A venv of its own, so an existing .venv is never touched.
              # (Re)create it when missing or built on another interpreter.
              venv=.venv-nix
              if [ ! -x "$venv/bin/python" ] || \
                 [ "$(readlink -f "$venv/bin/python")" != "$(readlink -f ${python}/bin/python)" ]; then
                echo "Creating virtual environment in $venv..."
                rm -rf "$venv"
                uv venv "$venv" --python ${python}/bin/python --prompt dianna
              fi
              source "$venv/bin/activate"

              # Reinstall whenever pyproject.toml or the pinned Playwright changes.
              stamp="$(sha256sum pyproject.toml | cut -d' ' -f1)-${playwrightVersion}"
              if [ "$(cat "$venv/.dianna-installed" 2>/dev/null)" != "$stamp" ]; then
                echo "Installing dianna with all extras..."
                uv pip install -e ".[dev,docs,text,dashboard,notebooks]" \
                  "playwright~=${playwrightVersion}.0" \
                  && echo "$stamp" > "$venv/.dianna-installed"
              fi

              if [ "$(cat "$venv/.dianna-installed" 2>/dev/null)" = "$stamp" ]; then
                echo "DIANNA dev shell ready. Run: jupyter notebook tutorials/overview.ipynb"
              else
                echo "ERROR: installing dianna failed, see above. Re-enter the shell to retry." >&2
              fi
            '';
          };
        });
    };
}
