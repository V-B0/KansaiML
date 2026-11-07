#!/bin/bash
# Turns a folder of kansaiml .deb files into an apt repository you can host as static files (GitHub Pages, any web
# server). Needs apt-utils (apt-ftparchive) and, to sign it, gnupg with your key.
#
#   packaging/debian/make-apt-repo.sh DEBS_DIR REPO_DIR [GPG_KEY_ID]
#
# Without a key the repository is unsigned and apt refuses it unless users mark it trusted, which they shouldn't have
# to. With a key, users install with:
#
#   curl -fsSL https://<your-host>/kansaiml.gpg | sudo tee /usr/share/keyrings/kansaiml.gpg > /dev/null
#   echo "deb [signed-by=/usr/share/keyrings/kansaiml.gpg] https://<your-host> stable main" | sudo tee /etc/apt/sources.list.d/kansaiml.list
#   sudo apt update && sudo apt install kansaiml
set -euo pipefail
DEBS="$1"; REPO="$2"; KEY="${3:-}"
mkdir -p "$REPO/pool/main"
cp "$DEBS"/kansaiml_*.deb "$REPO/pool/main/"
cd "$REPO"
for arch in $(ls pool/main/*.deb | sed -E 's/.*_([a-z0-9]+)\.deb$/\1/' | sort -u); do
  mkdir -p "dists/stable/main/binary-$arch"
  apt-ftparchive --arch "$arch" packages pool/main > "dists/stable/main/binary-$arch/Packages"
  gzip -9fk "dists/stable/main/binary-$arch/Packages"
done
apt-ftparchive -o APT::FTPArchive::Release::Origin=KansaiML -o APT::FTPArchive::Release::Suite=stable \
  -o APT::FTPArchive::Release::Codename=stable -o APT::FTPArchive::Release::Components=main \
  -o "APT::FTPArchive::Release::Architectures=$(ls dists/stable/main | sed 's/binary-//' | tr '\n' ' ')" \
  release dists/stable > dists/stable/Release
if [ -n "$KEY" ]; then
  gpg --batch --yes --default-key "$KEY" --clearsign -o dists/stable/InRelease dists/stable/Release
  gpg --batch --yes --default-key "$KEY" -abs -o dists/stable/Release.gpg dists/stable/Release
  gpg --batch --yes --export "$KEY" > kansaiml.gpg
  echo "signed with $KEY; publish $REPO as is"
else
  echo "UNSIGNED: give a GPG key id as the third argument before publishing this"
fi
