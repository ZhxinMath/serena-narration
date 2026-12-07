# Serena 科普配音

把同一位合成女声用于不同稿件。适合普通话科普视频、分镜旁白和教程。技能附带固定参考音频，支持自动重录、声线检查、音高检查和逐镜对时。

[试听 8.72 秒参考声线](assets/serena.wav) · [完整工作流程](SKILL.md)

## 安装到 Codex

```sh
git clone https://github.com/ZhxinMath/serena-narration.git "${CODEX_HOME:-$HOME/.codex}/skills/serena-narration"
```

在新会话中输入「用 $serena-narration 给这份分镜配音，沿用 Serena 科普女声，给我开场试听和完整旁白」。

## GPU 环境

验证环境为 Linux、Python 3.12、CUDA 12.8、支持 BF16 的 NVIDIA GPU。准备 SoX、FFmpeg 和独立 Python 环境。以下命令从技能目录执行。根据驱动选择对应的 PyTorch 安装源。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install qwen-tts==0.1.1 transformers==4.57.3 librosa==1.0.1 numpy==2.3.5 soundfile==0.14.0
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir ../serena-model
export MODEL="$(cd ../serena-model && pwd)"
```

也可从 [ModelScope](https://modelscope.cn/models/Qwen/Qwen3-TTS-12Hz-1.7B-Base) 下载完整模型，保留 speech_tokenizer 子目录。权重约 4.5 GB。设置 MODEL 指向下载目录后即可离线推理。

## 本地试配

```sh
printf '%s\n' '你有没有想过，为什么天上的云看起来是白色的？' '我们先把镜头拉近，看看阳光穿过一颗小水滴时，会发生什么。' > lines.txt
python scripts/narrate.py --model "$MODEL" --input lines.txt --out run-01
python scripts/mix.py --clips run-01/selected --out mix-01
python scripts/narrate.py --model "$MODEL" --audit mix-01 --out audit-01
```

每次使用新目录。声学通过后 selected 包含逐段 WAV 和自然拼接的 narration.wav。mix-01/mix.wav 是响度处理版。报告 report.json 记录每段的种子、候选、基频、相似度和异常。退出码 2 时查阅报告或参数错误，按技能说明重录。语速处理、转写与试听的检查步骤见 SKILL.md。

## 使用已有远端 GPU

在远端部署相同版本的技能和模型。将下面的示例另存为本机 `~/.config/serena-narration/remote.json`，替换为实际路径。runner 是远端 Python 或兼容启动器。SSH 使用现有身份验证。任务输入、候选和结果会保存在远端独立目录。

```json
{
  "host": "gpu-host",
  "root": "/srv/tts",
  "model": "serena-model",
  "runner": "/srv/tts/.venv/bin/python",
  "skill": "serena-narration",
  "ffmpeg": "/usr/bin/ffmpeg"
}
```

```sh
python3 scripts/remote.py --input lines.txt --out run-02
python3 scripts/mix.py --clips run-02/selected --out mix-02
python3 scripts/remote.py --audit mix-02 --out audit-02
```

已有 SSH 复用连接时可传 `--socket`。本机只需 Python 3.9+、OpenSSH 和 FFmpeg。FFmpeg 未加入 PATH 时给 mix.py 传 `--ffmpeg`。

## 这条声线的来源

参考音频由 [Qwen3-TTS 1.7B CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) 的 Serena 合成。提示语为「像耐心的年轻老师和身边的朋友聊天，用温暖、松弛的普通话，带一点微笑和好奇心。声音柔和，音高适中偏低，吐字清楚，语速自然，轻轻收尾，避免播音腔和夸张重音。」

实际配音用 [1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) 加载固定 WAV 和对应文本，保留完整上下文。参考文件的 SHA-256、逐字稿和推理参数在 scripts/narrate.py 中。跨设备生成可能有差异，因此每次都重新测量。

217.43 Hz 是原 Serena 科普样片 49 个镜头各自中位音高的中位数。验收范围是此项目采用的默认值。音高和说话人向量用于筛查声音漂移，发音、亲切感和节奏仍需试听。

## 实测记录

- 参考样片的 49 段 Serena 与参考声线相似度最低为 0.98593。两版 Vivian 共 98 段，最高为 0.97848。据此将本项目的参考相似度下限定为 0.985。该值适用于这里的模型和计算方法。
- 用更严格的音高和转场标准回测原样片，17 段被标记复核。
- 另取三句云朵科普稿，逐段合成并混音后，中位音高为 220.98 Hz，标准差为 2.69 Hz。不同文本和设备的结果以本次 report.json 为准。
