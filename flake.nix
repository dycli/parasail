{
  description = "Parasail: native, lightweight, vendor-agnostic real-time voice + text + screen computer-use runtime for Wayland";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      each = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
      source = nixpkgs.lib.fileset.toSource {
        root = ./.;
        fileset = nixpkgs.lib.fileset.unions [
          ./Cargo.toml
          ./Cargo.lock
          ./src
          ./tests
        ];
      };
    in
    {
      packages = each (pkgs: {
        default = pkgs.rustPlatform.buildRustPackage {
          pname = "parasail";
          version = (nixpkgs.lib.importTOML ./Cargo.toml).package.version;
          src = source;
          cargoLock.lockFile = ./Cargo.lock;
          meta = {
            description = "Native, vendor-agnostic real-time voice + text + screen computer-use runtime for Wayland";
            license = nixpkgs.lib.licenses.asl20;
            mainProgram = "parasail";
            platforms = nixpkgs.lib.platforms.linux;
          };
        };
      });

      checks = each (pkgs: {
        package = self.packages.${pkgs.stdenv.hostPlatform.system}.default;
        clippy = self.packages.${pkgs.stdenv.hostPlatform.system}.default.overrideAttrs (old: {
          pname = "parasail-clippy";
          nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [ pkgs.clippy ];
          buildPhase = "cargo clippy --release --all-targets --offline -- -D warnings";
          doCheck = false;
          installPhase = "touch $out";
        });
        rustfmt =
          pkgs.runCommand "parasail-rustfmt"
            {
              nativeBuildInputs = [
                pkgs.cargo
                pkgs.rustfmt
              ];
            }
            ''
              cd ${source}
              cargo fmt -- --check
              touch $out
            '';
      });

      devShells = each (
        pkgs:
        let
          system = pkgs.stdenv.hostPlatform.system;
        in
        {
          default = pkgs.mkShell {
            inputsFrom = [ self.packages.${system}.default ];
            packages = [
              pkgs.cargo
              pkgs.clippy
              pkgs.rustc
              pkgs.rustfmt
              pkgs.nixfmt
            ];
          };
        }
      );

      formatter = each (pkgs: pkgs.nixfmt);
    };
}
