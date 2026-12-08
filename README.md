# FBS Room Simulator — 3D reconstruction v0.1

AI-powered 3D room reconstruction and furniture layout simulator.

현재 범위: 촬영 영상 → VGGT-Omega → RGB 포인트 클라우드 → 경량 Blender 측정 파일. 가구 배치 웹 편집기는 별도 후속 단계입니다.

## MOLAB에서 실행 (셀 복붙 불필요)

1. [MOLAB](https://molab.marimo.io/)에서 New notebook 메뉴의 GitHub mirror/synced notebook을 선택합니다.
2. 다음 노트북 URL을 입력합니다: https://github.com/SsaengJI17/fbs-room-simulator/blob/main/notebook.py
3. GPU를 활성화합니다.
4. 최초 1회 [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) 모델 접근을 신청합니다. 승인 후 Hugging Face 읽기 토큰을 발급하여 MOLAB Secrets에 HF_TOKEN으로 등록합니다. 토큰을 노트북 코드나 GitHub에 저장하지 않습니다.
5. Files 사이드바에서 개인 영상 파일을 업로드하고 실제 경로를 복사해 입력합니다. 여러 영상은 한 줄씩 입력합니다. 같은 공간, 같은 렌즈, 동일한 가구 배치로 촬영한 영상만 합칩니다.
6. 100프레임, Blender 75만 점(기본값)으로 시작합니다. GPU 사용량과 품질을 확인하고 300~500프레임까지 늘릴 수 있습니다.
7. **최신 GitHub 코드 가져오기 + 3D 복원 실행** 버튼을 누릅니다. 매번 main 브랜치를 별도 경로에 shallow clone(최신 커밋만 복제)하고 커밋 SHA를 기록합니다. 노트북 UI 자체가 바뀌었으면 MOLAB을 다시 열거나 새로고침합니다.
8. 출력 경로의 파일을 내려받습니다. GPU 세션 종료 전에 반드시 다운로드하거나 Drive 저장을 확인합니다.

첫 실행은 별도 Python 3.11 환경, PyTorch CUDA 12.8, 모델 가중치 및 bpy 설치가 필요합니다. 이후 같은 세션/캐시에서 재사용합니다. uv가 설치되어 있어야 합니다. 모델 접근 승인 및 실제 GPU 실행은 사용자가 해야 합니다.

## Google Drive (선택)

기본 경로는 로컬 Files 업로드/다운로드입니다. Drive 연결 시 gdrive-fsspec의 캐시된 OAuth 연결을 사용하는 선택 모드도 제공합니다.
- 이미 승인된 OAuth 세션이 해당 커널/환경에서 사용 가능한 경우, 입력 필드에 파일시스템에 표시되는 파일 경로를 한 줄씩 넣습니다.
- 출력 폴더를 지정하면 실행별 하위 폴더를 만들어 PLY, BLEND, JSON, TXT를 복사합니다. 실패 로그도 가능한 경우 복사합니다.
- 환경변수 FBS_GDRIVE_TOKEN_MODE의 기본값은 cache입니다. 인증이 설정되지 않았다면 먼저 기존 비공개 Drive 연결을 구성하세요. 단순 공유 링크 URL은 이 입력에 넣지 않습니다.
- Drive 인증은 실제 MOLAB 계정에서 검증해야 합니다. 실패 시 로컬 파일을 다운로드하세요. 개인 영상/로그 및 복원 파일을 공개 GitHub에 업로드하지 않습니다. MOLAB 노트북도 공개 공유 가능한 환경이므로 권한 및 공개 범위를 확인하세요.

## 출력

| 파일 | 역할 |
|---|---|
| FBS_room.blend | 경량 RGB 포인트 표시 및 측정용 Blender 4.5 파일 |
| FBS_room.ply | 경량 RGB 컬러 포인트 클라우드 |
| FBS_room_raw.ply | 보다 조밀한 점 집합 (기본 최대 300만 점; 완전한 무손실 원본은 아님) |
| reconstruction.json | 프레임, 점 개수, 모델 정보, GPU 및 축척 상태 |
| status.json | complete / partial / failed |
| run_log.txt | 실행 로그 및 오류 |
| points_for_blender.npz | Blender 생성 중간 데이터 (로컬 작업 공간) |

BLEND 생성에 실패해도 PLY 파일은 유지됩니다. 원본 영상의 해상도와 모델 추론 해상도는 다릅니다. 메시/텍스처 재구성, 가려진 면 복원, 실제 가구 자동 분리는 포함하지 않습니다.

## Blender 치수 보정

스캔의 초기 축척은 임의 단위이며 Z축 정렬도 근사입니다. **미보정 상태에서는 단위 표시를 실제 치수로 읽으면 안 됩니다.**

1. Blender 4.5 LTS 이상에서 FBS_room.blend를 엽니다.
2. ROOM_SCAN__UNCALIBRATED 객체를 선택합니다.
3. Tab → 편집 모드에서 Alt+A로 선택 해제한 뒤, 바닥 타일 3칸의 양 끝점에 해당하는 정점 2개를 선택합니다.
4. Tab → 객체 모드로 돌아옵니다.
5. Scripting 작업 공간의 Text Editor에서 01_CALIBRATE_TWO_VERTICES.py를 열어 Run Script를 누릅니다. 기본 기준 길이는 1.8m이며 다른 실측 기준으로도 변경할 수 있습니다.
6. Measure 도구 또는 정점 좌표를 이용해 가구 크기를 측정합니다. 필요한 경우 바닥 평면에 맞게 모델 회전 후 적용합니다.
7. 여러 위치의 기준 길이, 방의 가로·세로, 실측 가구 하나를 비교하여 오차를 기록합니다. 특정 구간을 강제로 늘이거나 줄이지 않습니다.
8. 보정된 별도 .blend 파일로 저장합니다.

RGB 속성은 ScanRGB로 보존됩니다. Solid/Material Preview를 전환해 확인하고 노트북이 느리면 25만~50만 점으로 재출력합니다. 포인트 표시는 Geometry Nodes를 사용하고 원래 점은 편집 모드에서 선택할 수 있습니다.

## 개발 구조

- notebook.py: MOLAB 화면, 실행 버튼, 최신 코드 조회
- pipeline.py: 의존성 설치, 입력 파일, 프레임 샘플링, VGGT-Omega, PLY, 로그, 선택적 Drive 저장
- export_blender.py: 독립 bpy 환경에서 BLEND 출력, 축척 보정 스크립트 내장
- test_pipeline.py: CPU 단위 테스트
- .github/workflows/smoke.yml: CPU 테스트 및 구문 검사

CPU 테스트: python -m unittest -v test_pipeline
노트북 검사: marimo check notebook.py

## 구현/검증 상태

실제 GPU 복원, 모델 승인, MOLAB Google Drive 및 Blender 표시 성능은 최초 실사용 검증이 필요합니다. 점 개수 제한은 성능을 위한 목표값이며 정확도 또는 파일 용량을 보장하지 않습니다.

공식 모델 및 원본 라이선스: https://github.com/facebookresearch/vggt-omega
MOLAB 문서: https://docs.marimo.io/guides/molab/
