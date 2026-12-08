import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

@app.cell
def _():
    import marimo as mo
    import os
    import shutil
    import subprocess
    import sys
    from datetime import datetime, timezone
    from pathlib import Path
    import uuid
    return Path, datetime, mo, os, shutil, subprocess, sys, timezone, uuid

@app.cell
def _(mo):
    mo.md("""
    # FBS Room Reconstruction · v0.1
    **VGGT-Omega → 컬러 포인트 클라우드 → Blender**

    1. 상단에서 NVIDIA GPU를 켜세요.
    2. 최초 1회 [VGGT-Omega 가중치 접근 승인](https://huggingface.co/facebook/VGGT-Omega)을 받고 MOLAB Secrets에 **HF_TOKEN** (읽기 권한)을 저장하세요.
    3. Files 사이드바에서 영상을 올린 후 실제 경로를 아래에 입력하거나, 이미 연결된 비공개 Google Drive 경로를 입력하세요.
    4. 설정 후 실행 버튼을 누르세요. 실행 직전에 GitHub main을 새로 받아오고 해당 커밋을 기록합니다.

    **주의:** 이 노트북과 저장소는 공개될 수 있습니다. 영상, 내부 문서, 결과물, 경로 및 인증 정보는 공유하지 마세요. 실제 영상은 공개 GitHub에 올리지 않습니다.
    결과물은 아직 실제 단위로 보정되지 않은 점 집합입니다. Blender에서 보정하세요.
    """)
    return

@app.cell
def _(mo, os, shutil, subprocess):
    _gpu = subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],capture_output=True,text=True) if shutil.which("nvidia-smi") else None
    _text = _gpu.stdout.strip() if _gpu and _gpu.returncode == 0 else "GPU 미확인 — 상단에서 GPU 켜기"
    mo.md(f"**GPU:** {_text}\n\n**HF_TOKEN:** {'설정됨' if os.getenv('HF_TOKEN') else '미설정 (또는 기존 Hugging Face 캐시 인증 사용)'}")
    return

@app.cell
def _(mo):
    local_inputs = mo.ui.text_area(label="로컬 영상/사진 경로 (한 줄에 하나, 폴더도 가능)",placeholder="Files 사이드바에서 실제 경로 확인",full_width=True)
    remote_inputs = mo.ui.text_area(label="Google Drive 입력 파일 경로 (선택, 한 줄에 하나)",placeholder="연결된 Drive 파일시스템에서 표시되는 경로",full_width=True)
    remote_output = mo.ui.text(label="Google Drive 출력 폴더 (선택)",placeholder="연결된 Drive의 비공개 폴더",full_width=True)
    checkpoint = mo.ui.text(label="로컬 체크포인트 경로 (선택, 보통 비움)",full_width=True)
    frame_count = mo.ui.slider(30,500,step=10,value=100,label="최대 프레임",show_value=True)
    confidence = mo.ui.slider(0,80,step=5,value=20,label="신뢰도 하위 제거 백분위",show_value=True)
    raw_points = mo.ui.dropdown(options={"100만":1000000,"300만":3000000,"500만":5000000},value="300만",label="원본 보관 포인트 상한")
    points = mo.ui.dropdown(options={"25만":250000,"50만":500000,"75만":750000,"100만":1000000},value="75만",label="Blender 포인트 상한")
    edge_filter = mo.ui.checkbox(value=True,label="깊이 경계 노이즈 제거")
    blend = mo.ui.checkbox(value=True,label=".blend 파일 생성 (실패해도 PLY 보존)")
    mo.vstack([local_inputs,remote_inputs,remote_output,checkpoint,frame_count,confidence,raw_points,points,edge_filter,blend])
    return blend, checkpoint, confidence, edge_filter, frame_count, local_inputs, points, raw_points, remote_inputs, remote_output

@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="최신 GitHub 코드 가져오기 + 3D 복원 실행",kind="primary")
    run_button
    return (run_button,)

@app.cell
def _(Path, blend, checkpoint, confidence, datetime, edge_filter, frame_count, local_inputs, mo, points, raw_points, remote_inputs, remote_output, run_button, shutil, subprocess, sys, timezone, uuid):
    mo.stop(not run_button.value,mo.md("영상 경로를 설정하고 실행 버튼을 누르세요."))
    mo.stop(not local_inputs.value.strip() and not remote_inputs.value.strip(),mo.md("입력 파일 경로가 필요합니다."))
    mo.stop(not shutil.which("git"),mo.md("git이 필요합니다."))
    # Fixed home folder; never run from a public Drive location or clone private data.
    _base = Path.home()/ "fbs_room_work"
    _base.mkdir(exist_ok=True)
    _tag=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:6]
    _checkout=_base/"code"/_tag
    _checkout.parent.mkdir(exist_ok=True)
    _out=_base/"output"/_tag
    _out.parent.mkdir(exist_ok=True)
    _result=None
    _revision="unavailable"
    try:
        subprocess.run(["git","clone","--depth","1","--branch","main","https://github.com/SsaengJI17/fbs-room-simulator.git",str(_checkout)],check=True)
        _revision=subprocess.check_output(["git","-C",str(_checkout),"rev-parse","HEAD"],text=True).strip()
        print("Running commit:",_revision,flush=True)
        _args=[sys.executable,str(_checkout/"pipeline.py"),"run",
               "--local",local_inputs.value,"--remote-input",remote_inputs.value,
               "--remote-output",remote_output.value,"--out",str(_out),
               "--cache",str(_base/"cache"),"--revision",_revision,
               "--limit",str(frame_count.value),"--confidence",str(confidence.value),
               "--raw-points",str(raw_points.value),"--points",str(points.value),
               "--checkpoint",checkpoint.value]
        if edge_filter.value:
            _args.append("--edge-filter")
        if blend.value:
            _args.append("--blend")
        _result=subprocess.run(_args).returncode
        _summary=f"종료 코드: {_result}. 파일 목록을 확인하세요."
    except Exception as _exc:
        _out.mkdir(exist_ok=True)
        (_out/"launcher_error.txt").write_text(str(_exc),encoding="utf-8")
        _summary="실행 시작 실패: "+str(_exc)
    result_dir=_out
    run_revision=_revision
    mo.md(f"**{_summary}**\n\n커밋: {_revision}\n\n결과 폴더: {result_dir}\n\n세션 종료 전 다운로드 또는 Drive 저장 여부 확인.")
    return result_dir, run_revision

@app.cell
def _(mo, result_dir):
    _files=sorted(p for p in result_dir.iterdir() if p.is_file() and p.suffix in {".blend",".ply",".json",".txt"})
    # Use file browser for large files, no in-memory copy of point clouds here.
    _small=[mo.download(data=p.read_bytes(),filename=p.name,label=p.name+" 다운로드") for p in _files if p.suffix in {".json",".txt"} and p.stat().st_size<5_000_000]
    mo.vstack([mo.md("### 결과 파일\n"+"\n".join(f"- {p.name} — {p.stat().st_size/1_000_000:.2f} MB" for p in _files)),mo.md("큰 PLY/BLEND 파일은 Files 사이드바에서 결과 경로를 열어 다운로드하세요. 아래는 작은 로그 및 보고서입니다."),*_small])
    return

if __name__ == "__main__":
    app.run()
