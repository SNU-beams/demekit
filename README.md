# demekit

DEME(GPU DEM)로 다이 압분을 돌리는 Python 패키지. yaml 파일만 써서 충전 → 가압 → 유지 단계를 실행한다.

## 폴더 구조

```
lib/mat/      재료 라이브러리 (materials:, pairs:)
lib/powder/   분말 라이브러리 (powders:, PSA 파일은 powder yaml 기준 상대경로)
lib/run/      실행 파일 하나 = 계산 하나 (조성, 다이, 벽, 단계, 출력)
src/demekit/  코드 (force_models/hertz_rstar.cu 포함)
rules.md      시간 간격·서보·종료 조건 등 제어 규칙
```

run yaml의 `libraries:`는 run 파일 위치 기준 상대경로다. 생략하면 `../mat`, `../powder`.
yaml 키 형식은 `ASSB_yaml_schema.md` 참고.

## 실행

모든 명령은 이 폴더(README가 있는 곳)에서 실행한다. WSL이면 Windows 드라이브는 `/mnt/d/...`.

### 1. yaml 검사 (GPU 안 씀)

```bash
PYTHONPATH=src python -m demekit.config lib/run/내런.yaml
```

키 오타·단위·누락을 한꺼번에 알려주고, SI로 바꾼 최종 값을 출력한다.

### 2. 계산 없이 배치만 확인 (GPU 안 씀)

```bash
PYTHONPATH=src python -m demekit.run lib/run/내런.yaml --check
```

입자 수, 템플릿 수, 충전 높이, 자동 시간 간격을 출력 폴더에 남긴다.

### 3. 실행

```bash
PYTHONPATH=src python -m demekit.run lib/run/내런.yaml
```

| 옵션 | 뜻 |
|---|---|
| `--out DIR` | 출력 폴더 (기본: run yaml의 `output.dir`) |
| `--overwrite` | 비어 있지 않은 출력 폴더에 덮어쓰기 |
| `--resume N` | 중단된 계산을 `frames/spheres_N.csv`부터 이어서 (충전 단계, 구 입자만) |

출력 폴더가 비어 있지 않으면 `--overwrite` 없이는 시작하지 않는다.

### 4. 후처리

```bash
PYTHONPATH=src python -m demekit.plots <출력 폴더>
PYTHONPATH=src python -m demekit.stress <출력 폴더> [stage ...]
```

- `plots`: `compaction.png`(압력–고체분율), `history.png`(압력·층 높이·v_rms–시간)
- `stress`: `stages/<stage>_contacts.csv`에서 입자별 압력·von Mises 계산 (구 입자만)

### 그 밖의 단독 도구

```bash
PYTHONPATH=src python -m demekit.psa lib/run/내런.yaml --out DIR
PYTHONPATH=src python -m demekit.templates lib/run/내런.yaml --out DIR
```

- `psa`: PSA → 크기 구간 → 입자 개수 배분만
- `templates`: 입자 템플릿(구·클럼프·메쉬)만 만들어 확인

## 출력 폴더

| 파일 | 내용 |
|---|---|
| `resolved_config.yaml` | 실제로 쓴 값 (SI) |
| `timeseries.csv` | 청크마다 한 행: 시간, 단계, 벽 위치·힘·압력, 고체분율, v_rms |
| `frames/` | `output.frames.every`마다 입자 CSV |
| `stages/` | 단계의 `save:`로 요청한 스냅샷 (VTK, 접촉, 응력) |
| `run_log.txt` | 단계 요약과 경고 |

입출력 단위는 전부 SI.

입자 파일(`frames/spheres_*.csv`, `stages/*_clumps.csv`, `*_stress.csv`, `*_spheres.vtk`)에는 입자마다 재료 번호 `material`이 들어간다.
번호는 `templates.yaml` 맨 위 `materials:` 목록의 순서(0부터)다.
