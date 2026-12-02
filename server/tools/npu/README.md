# Voiceprints on the NPU

`npu_embed_server.py` is the voiceprint service the server's `infer.embedder()` calls: it turns one sentence's PCM into
one unit voiceprint, with **CAM++ on the RK3566's NPU**, in about 0.2 s (CPU: 0.5–2 s, ReDimNet2 B6 on CPU: about 2 s).

It runs **on the NAS host, not in a container**. rknn-toolkit-lite2 checks for `/dev/dri/renderD129` inside containers
(RK3588's second NPU); the RK3566 has only `renderD128`, and remapping one onto the other does not pass the check. On
the host, in a venv, it just works.

```
AllDayRec container ──POST /embed (int16 PCM)──> npu_embed_server.py (host, :8799) ──> CAM++ .rknn ──> 192 floats
```

## Files

| file | what |
| --- | --- |
| `npu_embed_server.py` | the service: `/embed`, `/health`, `/metrics` |
| `alldayrec-npu.service` | systemd unit: starts at boot, `Restart=always`, appends its log next to it |
| `start-npu.sh` | starts it in the background without systemd (a first run) |
| `sweep_owner_min.py` | the `OWNER_MIN`/voiceprint numbers this model's scale calls for, from a live database |

## Install

The NAS runs Debian 12 (aarch64). Its install directory here is `/vol1/alldayrec/rknn-test` (the unit and the defaults
in the service name it; see `MODEL`/`NPU_VOICEPRINT_MODEL` to put it elsewhere).

```sh
cd /vol1/alldayrec/rknn-test
python3 -m venv venv
./venv/bin/pip install rknn-toolkit-lite2==2.5.0 kaldi-native-fbank numpy
# the model: campplus-npu.rknn, sha256 80590e4339efaf678a92cb3ac6ca828fc3e516d8a818fa3df77fbed12c49d20d
cp alldayrec-npu.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now alldayrec-npu
curl -fsS http://127.0.0.1:8799/health   # {"ok":true,"model":"campplus-npu.rknn","dim":192,"frames":200}
```

The container side is three variables (see `.env.example`): `NPU_EMBED_URL=http://<nas>:8799/embed`,
`NPU_EMBED_TIMEOUT=30`, and `NPU_EMBED_MODEL`/`NPU_EMBED_DIM` — the service's `/health` is checked against them at
start, and the server **refuses to run** when they disagree: voiceprints of another model do not match the ones
already stored (a 192/512 mix once made every pass fail on a matmul).

## The model

`campplus-npu.rknn` is `3dspeaker_speech_campplus_sv_zh-cn_16k-common` (CAM++), 192-dim, converted for the RK3566.
Measured on 24 controlled segments: same speaker 0.77, others 0.44, EER 0.004 (ReDimNet2 B6: 0.000, ERes2Net: 0.002).

**ReDimNet2 B6 cannot be converted** (rknn-toolkit2 2.3.2 and 2.5.0 both fail in `graph_optimizer.fuse_ops →
infer_shapes` with `KeyError: '/backbone/stage4/stage4.9/tcm/tcm.2/Add_output_0_slice_conv_rs'`; onnxsim's shape
fixes do not move it). That is why the voiceprints here are CAM++'s.

### Converting again

1. **On x86**, with **rknn-toolkit2 2.3.2** — the version must match the board's `librknnrt` (2.3.2); a 2.5.0 file is
   refused with `RKNN Model version: 2.5.0 not match with rknn runtime version: 2.3.2`. The aarch64 toolkit cannot
   build at all (`failed to open rknpu module`).
2. Fix the input shape with onnxsim: `x [1, 200, 80]` — the model takes fbank features, not samples, and the NPU needs
   a static length. 200 frames = 2 s at a 10 ms hop. (3102 → 1040 nodes after simplification.)
3. Convert, then copy the `.rknn` here and update `NPU_EMBED_SHA256` (and `NPU_EMBED_MODEL`, if the file name changes)
   on the container side, so the stored rows' model tag moves with it.

### The same sentence, three ways

Per sentence, the vectors this service returns differ from other ways of running CAM++ — keep one of them per instance:

| | cosine to this service's vector |
| --- | --- |
| CPU, same 2 s windows (`fbank` + CMN + window mean) | **0.987** (min 0.954) |
| CPU, one whole-span pass (what sherpa-onnx's extractor does) | 0.910 (min 0.364) |

Speaker identification on real labelled conversations was the same within noise (83.3 % / 80.0 % / 83.3 % closed-set
over 30 sentences), so this is about **mixing vectors**, not about which one hears people better.

## Thresholds

`OWNER_MIN`, `PEOPLE_MIN`, `DIAR_TH`… are on the model's scale, not the previous model's: the same numbers on another
model either merge strangers or split one person into many. `sweep_owner_min.py` prints the current database's
distribution against the owner bank:

```sh
./venv/bin/python sweep_owner_min.py --db /vol1/alldayrec/app/data/main/live.db --bank /vol1/alldayrec/app/data/main/owner-redimnet2.npz
```

Measured on this NAS's database (2026-12-01): clusters labelled 我 sit at 0.48–0.61 against the owner bank, other
people's at −0.12–0.57 (the tail is short and noisy clusters), so 0.50 was within noise of the best split; re-run the
sweep once more of the owner's clusters have accumulated.

## Troubleshooting

| symptom | cause |
| --- | --- |
| `RKNN Model version … not match … runtime version` | the `.rknn` was built by another toolkit version |
| `failed to open rknpu module` | the toolkit is running on aarch64 to *build*: build on x86 |
| `Catch exception when set npu core mode` | `core_mask` passed to `init_runtime()`; the RK3566 has one NPU |
| `Broken pipe` in the log | the caller's timeout expired first; harmless, it is counted, not raised |
| container exits: `npu voiceprints: … runs X at N dims, this server expects Y` | `NPU_EMBED_MODEL`/`NPU_EMBED_DIM` and the service disagree |
| every sentence labelled `S?` | the service is down: `/health` from the container's network, then `systemctl status alldayrec-npu` |
