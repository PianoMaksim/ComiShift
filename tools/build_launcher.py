"""Build the Windows GUI launcher from window_entry.cs and the public SVG."""
from pathlib import Path
import os
import struct
import subprocess
import tempfile
from PyQt6.QtCore import QByteArray, QBuffer, QIODevice
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtSvg import QSvgRenderer


def icon_bytes(svg: Path) -> bytes:
    renderer = QSvgRenderer(str(svg))
    if not renderer.isValid():
        raise ValueError(svg)
    sizes = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)
    header = bytearray(struct.pack('<HHH', 0, 1, len(sizes)))
    pixels = bytearray()
    for size in sizes:
        image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(0)
        with QPainter(image) as painter:
            renderer.render(painter)
        png = QByteArray()
        buf = QBuffer(png)
        if not buf.open(QIODevice.OpenModeFlag.WriteOnly) or not image.save(buf, 'PNG'):
            raise OSError('无法编码图标')
        buf.close()
        offset = 6 + 16 * len(sizes) + len(pixels)
        header.extend(struct.pack('<BBBBHHII', size % 256, size % 256, 0, 0, 1, 32, len(png), offset))
        pixels.extend(bytes(png))
    return bytes(header + pixels)


def main() -> None:
    tools = Path(__file__).resolve().parent
    dest = tools.parent / 'ComiShift.exe'
    if dest.exists():
        raise FileExistsError(f'请在空白构建目录中运行，保留已有文件 {dest}')
    svg = tools / 'icon.svg'
    if svg.read_bytes() != (tools.parent / 'app/resources/icons/logo.svg').read_bytes():
        raise ValueError('启动器和窗口备用图标不一致')
    compiler = Path(os.environ['SystemRoot']) / 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    if not compiler.is_file():
        raise FileNotFoundError(compiler)
    with tempfile.TemporaryDirectory(dir=tools.parent) as temp:
        icon = Path(temp) / 'comishift.ico'
        icon.write_bytes(icon_bytes(svg))
        binary = Path(temp) / dest.name
        subprocess.run([str(compiler), '/nologo', '/target:winexe', '/platform:x64', '/optimize+',
                        '/codepage:65001', '/reference:System.Windows.Forms.dll',
                        '/win32icon:' + str(icon), '/out:' + str(binary), str(tools / 'window_entry.cs')],
                       check=True, cwd=temp)
        binary.rename(dest)


if __name__ == '__main__':
    main()
