"""Align the right-hand containment panels of two cylinder-wake recordings by step."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont
from warpSPH.runner.media import encodeFrames


def frame_paths(directory):
    return {int(path.stem.removeprefix('frame_')): path for path in directory.glob('frame_*.png')}


def compare_closeups(left_directory, right_directory, output, *,
                    labels=('Generic continuity', 'Rigid-wall continuity'),
                    heading='Cartesian cylinder wake', frame_times=None, framerate=10):
    left, right = frame_paths(left_directory), frame_paths(right_directory)
    shared = left.keys() & right.keys()
    if frame_times is not None:
        shared &= frame_times.keys()
    shared = sorted(shared)
    if not shared:
        raise ValueError('The two recordings have no corresponding steps')

    title = ImageFont.truetype('DejaVuSans-Bold.ttf', 26)
    caption = ImageFont.truetype('DejaVuSans.ttf', 21)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        for number, index in enumerate(shared):
            canvas = Image.new('RGB', (1254, 666), '#f5f7f9')
            draw = ImageDraw.Draw(canvas)
            step = index + 1 if index else 0
            time = step * 0.00025 if frame_times is None else frame_times[index]
            draw.text((627, 15), f'{heading} · step {step} · t = {time:.5f}',
                      font=caption, fill='#25333f', anchor='mt')
            for x, frames, label in zip((10, 636), (left, right), labels, strict=True):
                draw.text((x + 304, 50), label, font=title, fill='#162530', anchor='mt')
                with Image.open(frames[index]) as source:
                    if source.size != (1248, 576):
                        raise ValueError(f'Expected the standard 1248 × 576 wake close-up in {frames[index]}')
                    panel = source.crop((746, 145, 1112, 464)).resize((608, 530), Image.Resampling.LANCZOS)
                    canvas.paste(panel, (x, 93))
            draw.text((627, 637), 'Red markers show fluid centres inside the disc',
                      font=caption, fill='#25333f', anchor='mt')
            canvas.save(Path(scratch) / f'frame_{number:06d}.png')
        video = encodeFrames(scratch, framerate=framerate, gif=False)
        if video is None:
            raise RuntimeError('The comparison video could not be encoded')
        Path(video).replace(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('generic', type=Path, help='Generic run images directory')
    parser.add_argument('rigid', type=Path, help='Rigid-wall continuity run images directory')
    parser.add_argument('output', type=Path, help='Destination MP4')
    args = parser.parse_args()
    compare_closeups(args.generic, args.rigid, args.output)
