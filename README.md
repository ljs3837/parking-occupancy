# 주차면 점유 관제 프로젝트

여러 CCTV에서 같은 주차면을 하나로 묶고 점유와 빈자리를 표시하는 4인 팀 프로젝트입니다.

## 담당 영역

| 담당 | 폴더 | 첫 결과 |
|---|---|---|
| 인식·추적 | src/parking/perception | 한 카메라의 점유 결과 |
| 매칭·통합 | src/parking/fusion, configs | 매핑표와 통합 상태 |
| 관제·UI | src/parking/app, src/parking/backend | PyQt 통합 UI·저장·현황 |
| 정답·검증 | evaluation | 정답과 평가 결과 |

## 개발 순서

1. 카메라·주차면 수, 점유 정의와 정답 기준 확정
2. 단일 카메라 점유 판정과 샘플 기반 관제 개발
3. 입출차·가림 처리
4. 여러 카메라 통합
5. 전체 연결과 평가

UI는 `src/parking/app`(PyQt6)에서 통합합니다. 인식·서버는 Python 기준입니다.
설정은 설명용 예시입니다. 실제 배치에 맞게 수정하세요.
`.env.example`을 참고해 로컬 `.env`를 작성합니다. 영상과 모델은 별도로 공유합니다.

요구사항과 규격은 docs/, 협업 규칙은 CONTRIBUTING.md를 참고하세요.

## 앱 실행

Python **3.11** Conda 환경 `parking` 기준입니다.

```bash
conda activate parking
python src/main.py
```

PyQt6 통합 앱입니다. 색인·(예정)관제·학습을 한 실행 파일에서 엽니다.

## 개발 환경 설치

Anaconda 또는 Miniconda 터미널에서 프로젝트 폴더로 이동한 뒤 실행합니다.
이미 `parking` 환경이 있으면 생성 명령을 생략하고 패키지 설치만 하면 됩니다.

```bash
conda create -n parking python=3.11 -y
conda activate parking
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python --version   # 3.11.x 확인
python -m pip list
```

패키지 목록은 `requirements.txt`에서 관리하며 버전은 아직 고정하지 않았습니다.

## 주차 칸 탐지 실험

YOLO11s 학습·비교·적용 방법은 [실험 문서](docs/parking-line-experiments.md)를 참고하세요.

## CARLA 주차장 CCTV 4대

CARLA 0.9.16의 `Town04_Opt` 주차장을 네 모서리에서 동시에 촬영합니다. 카메라 높이는 9m, 수평 화각은 75°입니다. 위치와 시선 방향은 미터 단위로 바꿀 수 있습니다. [카메라 설정](configs/carla_town04_cctv.json) · [주차면 중심 좌표 출처](https://github.com/qintonguav/e2e-parking-carla/blob/master/data_generation/parking_position.py)

동봉된 120초 녹화본은 CARLA 서버 없이 관제에서 재생할 수 있습니다. 관제 화면을 하나씩 선택해 같은 주차장의 1~4번 영상을 차례로 지정한 뒤 재생을 누르세요. [중앙주차장 1~4](data/observe/carla/20261202-213602-939944) · [도심안뜰주차장 1~4](data/observe/carla/20261203-102144-250700) · [대형시장주차장 1~4](data/observe/carla/20261203-152208-827576)

Windows PowerShell에서 프로젝트 폴더를 열고 실행합니다. CARLA Python 패키지를 처음 사용할 때는 `.\.venv\Scripts\python.exe -m pip install carla==0.9.16`으로 설치합니다. 서버의 기본 설치 위치는 `%LOCALAPPDATA%\CARLA\0.9.16`입니다. [공식 Windows 서버 다운로드](https://github.com/carla-simulator/carla/releases/tag/0.9.16)

```powershell
Start-Process "$env:LOCALAPPDATA\CARLA\0.9.16\CarlaUE4.exe" -ArgumentList '-RenderOffScreen' -WindowStyle Hidden
.\.venv\Scripts\python.exe src\main.py --carla-live
```

서버가 이미 실행 중이면 두 번째 명령만 실행합니다. 일반 실행으로 앱을 열었을 때는 **관제 → CARLA 라이브 연결**을 누릅니다. CAM01~CAM04는 같은 시뮬레이션 프레임을 표시합니다. 차량 5대는 60초 동안 주차·출차하고 다음 60초 동안 경로를 되짚습니다.

두 번째 장면은 `Town10HD_Opt`의 도심 안뜰입니다. 관제의 주차장 목록에서 **도심 안뜰 · 혼합 주차면**을 선택해 라이브로 연결하거나, 서버가 실행 중일 때 `.\.venv\Scripts\python.exe src\main.py --carla-neighborhood`로 바로 여세요. 네 CCTV가 직각·사선·단독 주차면, 차량과 보행자를 동시에 보여 줍니다. 이 실행은 영상을 메모리에서만 표시합니다. [안뜰 카메라와 주차면 배치](configs/carla_neighborhood_cctv.json)

Town05의 **대형 시장 주차장**은 기존 60면과 옆 포장 광장에 추가한 48면을 합쳐 총 108면입니다. 관제 목록에서 선택하거나 `.\.venv\Scripts\python.exe src\main.py --carla-large`로 라이브를 열 수 있습니다. 같은 장면을 120초간 녹화하려면 라이브를 해제하고 아래 명령을 실행하세요. 각 카메라의 영상은 촬영 시각 폴더에 `대형시장주차장1.mp4`부터 `대형시장주차장4.mp4`까지 저장됩니다. [시장 주차장 카메라 설정](configs/carla_large_cctv.json)

```powershell
.\.venv\Scripts\python.exe scripts\record_carla_cctv.py --config configs\carla_large_cctv.json --parking-traffic --seconds 120 --fps 15
```

**인식 표시**를 켜고 주차면 모델을 선택하면 주차면 윤곽을 볼 수 있습니다. **차량 인식**을 켜면 차량 박스와 대수도 함께 표시됩니다. 차량만 보려면 모델 목록에서 **YOLOv8n 차량만**을 선택합니다.

녹화하려면 앱에서 라이브 연결을 해제한 뒤 `.\.venv\Scripts\python.exe scripts\record_carla_cctv.py`를 실행합니다. 기본 녹화는 1280×720, 15fps, 10초입니다. 녹화본은 관제에서 카메라 화면을 선택한 다음 오른쪽 영상 목록에서 개별 파일을 눌러 엽니다. 녹화 길이와 프레임률은 `--seconds`와 `--fps`, 서버 주소는 `--host`와 `--port`, 카메라 설정 파일은 `--config`로 지정합니다.

차량 5대의 입차·주차·후진 출차를 촬영하려면 `.\.venv\Scripts\python.exe scripts\record_carla_cctv.py --parking-traffic`를 실행합니다. 기본 60초 동안 같은 프레임으로 촬영한 카메라별 MP4와 4분할 영상 `CCTV_4view.mp4`가 `data/observe/carla`의 새 녹화 폴더에 저장됩니다. `session.json`에는 각 차량의 주차 및 출차 시각이 기록됩니다.
