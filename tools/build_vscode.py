"""Package the VS Code extensions (vscode/ and vscode-instructor/) as .vsix files, with no Node needed

    python tools/build_vscode.py [-o FOLDER]

A .vsix is a zip of the extension's files and a manifest. Install it with
``code --install-extension kilojoule-VERSION.vsix``, or with **Install from
VSIX…** in the Extensions view.
"""

import argparse
import json
import re
import time
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

ROOT = Path(__file__).resolve().parent.parent
SOURCES = (ROOT / "vscode", ROOT / "vscode-instructor")
#: what goes in, relative to its folder (the tests stay out)
FILES = ("package.json", "README.md", "CHANGELOG.md", "src/*.js", "media/*", "snippets/*")
#: where the readme's pictures (vscode/images/) are on the web: they aren't in the
#: package, and the Marketplace shows only pictures with an https address
PICTURES = "https://raw.githubusercontent.com/johnfmaddox/kilojoule/devel/vscode/"
TYPES = {".js": "application/javascript", ".json": "application/json", ".md": "text/markdown",
         ".css": "text/css", ".svg": "image/svg+xml", ".png": "image/png", ".txt": "text/plain",
         ".vsixmanifest": "text/xml"}


def manifest(package):
    """The .vsixmanifest VS Code and the Marketplace read"""
    def asset(kind, path):
        return f'    <Asset Type="{kind}" Path="extension/{path}" Addressable="true"/>\n'

    return f"""<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011">
  <Metadata>
    <Identity Language="en-US" Id={quoteattr(package['name'])} Version={quoteattr(package['version'])} Publisher={quoteattr(package['publisher'])}/>
    <DisplayName>{escape(package['displayName'])}</DisplayName>
    <Description xml:space="preserve">{escape(package['description'])}</Description>
    <Tags>{escape(','.join(package.get('keywords', [])))}</Tags>
    <Categories>{escape(','.join(package.get('categories', [])))}</Categories>
    <GalleryFlags>Public</GalleryFlags>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value={quoteattr(package['engines']['vscode'])}/>
      <Property Id="Microsoft.VisualStudio.Code.ExtensionDependencies" Value={quoteattr(','.join(package.get('extensionDependencies', [])))}/>
      <Property Id="Microsoft.VisualStudio.Code.ExtensionPack" Value=""/>
      <Property Id="Microsoft.VisualStudio.Code.ExtensionKind" Value="workspace"/>
      <Property Id="Microsoft.VisualStudio.Services.Links.Source" Value={quoteattr(package['repository']['url'])}/>
    </Properties>
    <License>extension/LICENSE.txt</License>
    <Icon>extension/{package['icon']}</Icon>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code"/>
  </Installation>
  <Dependencies/>
  <Assets>
{asset('Microsoft.VisualStudio.Code.Manifest', 'package.json')}{asset('Microsoft.VisualStudio.Services.Content.Details', 'README.md')}{asset('Microsoft.VisualStudio.Services.Content.License', 'LICENSE.txt')}{asset('Microsoft.VisualStudio.Services.Icons.Default', package['icon'])}  </Assets>
</PackageManifest>
"""


def readme(text):
    """The README, its pictures linked by their web addresses"""
    return re.sub(r"(!\[[^\]]*\]\()(images/)", rf"\g<1>{PICTURES}\2", text)


def content_types(names):
    """The [Content_Types].xml every such zip has"""
    kinds = sorted({Path(n).suffix for n in names})
    rows = "".join(f'<Default Extension="{k}" ContentType="{TYPES[k]}"/>' for k in kinds)
    return ('<?xml version="1.0" encoding="utf-8"?>\n'
            f'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">{rows}</Types>\n')


def build(output=ROOT / "dist", source=SOURCES[0]):
    """Write the .vsix of the extension in `source` to the folder `output`, and return its path"""
    package = json.loads((source / "package.json").read_text(encoding="utf-8"))
    files = {f"extension/{f.relative_to(source).as_posix()}": f.read_bytes()
             for pattern in FILES for f in sorted(source.glob(pattern)) if f.is_file()}
    files["extension/README.md"] = readme(files["extension/README.md"].decode()).encode()
    files["extension/LICENSE.txt"] = (ROOT / "LICENSE.txt").read_bytes()
    files["extension.vsixmanifest"] = manifest(package).encode()
    files["[Content_Types].xml"] = content_types(files).encode()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{package['name']}-{package['version']}.vsix"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as made:
        for name, data in files.items():
            # writestr's own mode is the owner's only (0600), which the files keep where
            # an editor unpacks them: installed for everybody on a Linux machine, as in
            # a container image, nobody else could then read the extension
            entry = zipfile.ZipInfo(name, time.localtime()[:6])
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            made.writestr(entry, data)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "dist", help="the folder to write in (default: dist)")
    output = parser.parse_args().output
    for source in SOURCES:
        print(build(output, source))


if __name__ == "__main__":
    main()
