#!/usr/bin/env python3
"""
start-moziokoshi.py
-------------------
OneDriveに保存された録音ファイルを自動的にコピー・リネームし、
Whisper large-v3 で文字起こし（txt, srt）を生成するスクリプト。

--diarize オプションを付けると pyannote.audio による話者分離も実行し、
「*_diarized.txt」を追加出力する。

前提:
  - Python 3.10+
  - ffmpeg がインストール済みであること
  - ネットワークからモデルを初回ダウンロードできること
  - (話者分離を使う場合) Hugging Face Token が環境変数 HF_TOKEN に設定されていること
"""

import os
import sys
import subprocess
import shutil
import datetime
import glob
from pathlib import Path
import argparse

# ========= 設定 =========
ONEDRIVE_DIR = "./data" # OneDriveの録音ファイル保存場所へのシンボリックリンク
WORK_DIR = str(Path.home() / "sound_data")
VENV_DIR = str(Path.home() / ".local/moziokoshi-venv")
MODEL_NAME = "large-v3"
OUTPUT_FORMATS = ["txt", "srt"]
TIMEZONE = datetime.timezone(datetime.timedelta(hours=9), "JST")
# ========================


def ensure_venv(extra_pkgs=None):
    """仮想環境が無ければ作成し、必要パッケージをインストール"""
    if not Path(VENV_DIR).exists():
        print(f"[INFO] Create venv at {VENV_DIR}")
        subprocess.run([sys.executable, "-m", "venv", VENV_DIR])

    pip_path = str(Path(VENV_DIR) / "bin" / "pip")
    python_path = str(Path(VENV_DIR) / "bin" / "python")

    # 必要パッケージ
    pkgs = ["openai-whisper", "torch"]
    if extra_pkgs:
        pkgs.extend(extra_pkgs)

    for pkg in pkgs:
        try:
            subprocess.run([python_path, "-m", "pip", "show", pkg],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            print(f"[INFO] Install {pkg} ...")
            subprocess.run([python_path, "-m", "pip", "install", "--upgrade", pkg])

    return python_path


def format_timestamp(ts: float) -> str:
    """UNIXタイムスタンプを yyyymmdd-HH_MM 形式に変換"""
    dt = datetime.datetime.fromtimestamp(ts, tz=TIMEZONE)
    return dt.strftime("%Y%m%d-%H_%M")


def transcribe(python_path: str, mp3_path: str, base_name: str, formats: list[str]):
    """Whisperで文字起こし（指定フォーマットのみ）"""
    outdir = WORK_DIR
    for fmt in formats:
        cmd = [
            python_path, "-m", "whisper", mp3_path,
            "--model", MODEL_NAME,
            "--language", "ja",
            "--task", "transcribe",
            "--output_dir", outdir,
            "--output_format", fmt,
            "--fp16", "False",
        ]
        print(f"[RUN ] Transcribe ({fmt}) → {base_name}.{fmt}")
        subprocess.run(cmd, check=True,
                       stdout=subprocess.DEVNULL,
                       stderr=subprocess.STDOUT)
    print(f"[DONE] {base_name}")





def diarize(mp3_path: str, diarized_txt: str):
    """pyannote.audio を使って話者分離 (環境変数HF_TOKENが必要)"""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("[WARN] HF_TOKEN が未設定のため、話者分離をスキップしました。")
        return

    try:
        from pyannote.audio import Pipeline
    except ImportError:
        print("[ERROR] pyannote.audio がインストールされていません。--diarize 用に再実行してください。")
        return

    print(f"[RUN ] Speaker diarization on {mp3_path}")
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization", use_auth_token=hf_token)
    diarization = pipeline(mp3_path)

    with open(diarized_txt, "w", encoding="utf-8") as f:
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            start = str(datetime.timedelta(seconds=round(turn.start)))
            end = str(datetime.timedelta(seconds=round(turn.end)))
            f.write(f"[{start}–{end}] {speaker}: \n")
    print(f"[DONE] Diarization → {diarized_txt}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diarize", action="store_true", help="Enable speaker diarization with pyannote.audio")
    parser.add_argument("-o", "--outputs", default="txt", help="出力フォーマットをカンマ区切りで指定 (例: txt,srt)")
    args = parser.parse_args()

    # 出力フォーマットをリストに変換
    output_formats = [fmt.strip() for fmt in args.outputs.split(",") if fmt.strip()]

    # 前提確認: ffmpeg
    if shutil.which("ffmpeg") is None:
        print("[ERROR] ffmpeg が見つかりません。 apt install ffmpeg で導入してください。")
        sys.exit(1)

    # venv & whisper インストール
    extra = ["pyannote.audio"] if args.diarize else None
    python_path = ensure_venv(extra_pkgs=extra)

    Path(WORK_DIR).mkdir(parents=True, exist_ok=True)

    # OneDriveからmp3を列挙
    files = glob.glob(os.path.join(ONEDRIVE_DIR, "*.mp3"))
    if not files:
        print("[INFO] 新しい mp3 は見つかりませんでした。")
        return

    for f in files:
        try:
            stat = os.stat(f)
            base_name = format_timestamp(stat.st_mtime)
            dst_mp3 = os.path.join(WORK_DIR, base_name + ".mp3")
            # 依頼された出力（txt/srtなど）
            requested = [fmt.strip() for fmt in output_formats if fmt.strip()]
            # どれが未作成か判定
            missing = [fmt for fmt in requested
                       if not Path(os.path.join(WORK_DIR, f"{base_name}.{fmt}")).exists()]
            # diarize の必要性
            need_diarize = False
            diarized_txt = os.path.join(WORK_DIR, base_name + "_diarized.txt")
            if args.diarize and not Path(diarized_txt).exists():
                need_diarize = True

            print(f"[INFO] Found: {os.path.basename(f)} (mtime={base_name})")

            # 何も作るものが無ければ完全スキップ
            if not missing and not need_diarize:
                print(f"[SKIP] {base_name} (all requested outputs already exist)")
                continue

            # WhisperやDiarizeを走らせる必要がある場合のみコピー
            if not Path(dst_mp3).exists():
                shutil.copy2(f, dst_mp3)
                print(f"[INFO] Copy  → {dst_mp3}")

            # Whisper（不足フォーマットだけ生成）
            if missing:
                transcribe(python_path, dst_mp3, base_name, missing)

            # 話者分離（未作成のときだけ）
            if need_diarize:
                diarize(dst_mp3, diarized_txt)

        except Exception as e:
            print(f"[ERROR] {f}: {e}")
            continue

if __name__ == "__main__":
    main()
