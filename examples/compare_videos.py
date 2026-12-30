#!/usr/bin/env python3
"""Decode two small matching test clips; create a contact sheet and numerical diagnostics.
Requires av, numpy, Pillow. These are not perceptual quality metrics. Whole clips are
loaded in memory; use at the documented small benchmark resolution/duration.
"""
import argparse, json, math
import av
import numpy as np
from PIL import Image, ImageDraw


def read(path):
    with av.open(str(path)) as c:
        v, a = c.streams.video[0], c.streams.audio[0]
        info = dict(width=v.width, height=v.height, fps=float(v.average_rate),
                    audio_rate=a.rate, audio_channels=len(a.layout.channels))
        frames, audio = [], []
        for packet in c.demux(v, a):
            for frame in packet.decode():
                if packet.stream.type == 'video':
                    frames.append(frame.to_ndarray(format='rgb24'))
                else:
                    x = frame.to_ndarray()
                    if not frame.format.is_planar:
                        x = x.reshape(-1, info['audio_channels']).T
                    if np.issubdtype(x.dtype, np.signedinteger):
                        x = x.astype(np.float32) / (np.iinfo(x.dtype).max + 1)
                    elif np.issubdtype(x.dtype, np.unsignedinteger):
                        mid = (np.iinfo(x.dtype).max + 1) / 2
                        x = (x.astype(np.float32) - mid) / mid
                    else:
                        x = x.astype(np.float32)
                    audio.append(x.reshape(info['audio_channels'], -1))
        arr, au = np.stack(frames), np.concatenate(audio, axis=-1)
        info.update(frames=len(arr), samples=au.shape[-1],
                    duration_s=len(arr) / info['fps'],
                    audio_rms=float(np.sqrt(np.mean(au * au))),
                    audio_peak=float(np.max(np.abs(au))),
                    mean_motion=float(np.abs(np.diff(arr.astype(np.float32), axis=0)).mean()),
                    mean=float(arr.mean()), std=float(arr.std()))
        return arr, au, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference'); p.add_argument('candidate'); p.add_argument('sheet')
    p.add_argument('reference_label', nargs='?', default='Reference')
    p.add_argument('candidate_label', nargs='?', default='Candidate')
    args = p.parse_args()
    a, aa, ia = read(args.reference); b, ba, ib = read(args.candidate)
    if a.shape != b.shape or ia['fps'] != ib['fps'] or ia['audio_rate'] != ib['audio_rate'] or ia['audio_channels'] != ib['audio_channels']:
        raise ValueError('Clips must have matching resolution/frame count/fps/audio rate/channels')
    x, y = a.astype(np.float32), b.astype(np.float32)
    mse = float(np.mean((x-y)**2))
    n = min(aa.shape[-1], ba.shape[-1]); ar, br = aa[:, :n].flatten(), ba[:, :n].flatten()
    corr = float(np.corrcoef(ar, br)[0,1]) if np.std(ar) and np.std(br) else None
    report = dict(reference=ia, candidate=ib, rgb_psnr=100 if mse == 0 else float(20*math.log10(255/math.sqrt(mse))),
                  rgb_mae=float(np.abs(x-y).mean()), audio_corr_at_zero_lag=corr)
    idx = [0, len(a)//2, len(a)-1]; tw = 384; th = round(tw*a.shape[1]/a.shape[2])
    out = Image.new('RGB', (tw*3, 2*(th+28)), (23,25,31)); dr = ImageDraw.Draw(out)
    for ri,(fs,label) in enumerate(((a,args.reference_label),(b,args.candidate_label))):
        for ci,i in enumerate(idx):
            at = (ci*tw,ri*(th+28)); dr.text((at[0]+8,at[1]+6),f'{label} | frame {i+1}',fill=(245,245,245))
            out.paste(Image.fromarray(fs[i]).resize((tw,th),Image.Resampling.LANCZOS),(at[0],at[1]+28))
    out.save(args.sheet,quality=92)
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__ == '__main__':
    main()