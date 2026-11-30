# Graph Report - kkc-main  (2026-11-30)

## Corpus Check
- 36 files · ~19,031 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 4 file(s) not represented in the graph (top: (none) 3, .toml 1)

## Summary
- 364 nodes · 733 edges · 18 communities (10 shown, 8 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 34 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `c2479453`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_commons.py
- AI 자취방 추천 서비스 — 제안서 초안 (팀 KKC)
- pandas
- pandas
- KKC · AI 자취방 추천 서비스 — Claude 작업 규칙
- .claude/CLAUDE.md
- install-plugins.sh script
- streamlit_app.py
- ui.py
- test_core.py
- augment
- fov.py

## God Nodes (most connected - your core abstractions)
1. `SubwayGraph` - 17 edges
2. `load_seoul_metro()` - 13 edges
3. `read_table()` - 13 edges
4. `add_osm_routes()` - 12 edges
5. `TransitGraph` - 11 edges
6. `col()` - 10 edges
7. `test_subway_transfer_cannot_shortcut_through_bus_stop()` - 10 edges
8. `_km()` - 9 edges
9. `train()` - 9 edges
10. `exif_fov()` - 9 edges

## Surprising Connections (you probably didn't know these)
- `다음 할 일` --references--> `SubwayGraph`  [INFERRED]
  README.md → src/kkc/commute/subway.py
- `다음 할 일` --references--> `train()`  [INFERRED]
  README.md → src/kkc/price/model.py
- `load()` --calls--> `load_fov_model()`  [EXTRACTED]
  app/streamlit_app.py → src/kkc/vision/fov.py
- `walk_station()` --calls--> `nearest_station_by_walk()`  [EXTRACTED]
  app/streamlit_app.py → src/kkc/commute/subway.py
- `rank_view()` --calls--> `converted_rent()`  [EXTRACTED]
  app/streamlit_app.py → src/kkc/price/model.py

## Import Cycles
- None detected.

## Communities (18 total, 8 thin omitted)

### Community 0 - "test_commons.py"
Cohesion: 0.06
Nodes (30): evaluate(), build_model(), exif_fov(), fov_from_focal_35mm(), load_fov_model(), predict_fov(), restore_standard_view(), standard_aspect() (+22 more)

### Community 1 - "AI 자취방 추천 서비스 — 제안서 초안 (팀 KKC)"
Cohesion: 0.11
Nodes (18): 1. 프로젝트 요약, 2. 목적 및 필요성, 3. 프로젝트 개요, 4. 기대효과 및 활용 방안, 5. 구현 계획 (초안), AI 자취방 추천 서비스 — 제안서 초안 (팀 KKC), 경쟁 서비스 비교, 기획 의도 (+10 more)

### Community 2 - "pandas"
Cohesion: 0.05
Nodes (35): add_osm_routes(), match(), _km(), _line(), load_seoul_metro(), load_station_coords(), _minutes(), nearest_station() (+27 more)

### Community 4 - "pandas"
Cohesion: 0.08
Nodes (23): compare_listings(), Claude Code 플러그인, KKC · AI 자취방 추천 서비스, 구조, 다음 할 일, 빠른 시작, 실제 데이터 넣기, band_for() (+15 more)

### Community 5 - "KKC · AI 자취방 추천 서비스 — Claude 작업 규칙"
Cohesion: 0.33
Nodes (5): graphify, KKC · AI 자취방 추천 서비스 — Claude 작업 규칙, 규칙, 이 프로젝트, 적용된 플러그인 (project scope, `.claude/settings.json`)

### Community 15 - "streamlit_app.py"
Cohesion: 0.06
Nodes (23): bus_commute(), deposit_text(), esc(), geocode(), img_b64(), leaflet_map(), load(), map_css() (+15 more)

### Community 16 - "ui.py"
Cohesion: 0.15
Nodes (9): gap_tag(), gap_label(), pick_photo(), sort_regions(), tradeoff_lines(), test_gap_label_only_outside_error_band(), test_pick_photo_by_room_cycles_and_falls_back(), test_sort_regions_both_directions_and_label() (+1 more)

### Community 17 - "test_core.py"
Cohesion: 0.11
Nodes (11): rank_view(), col(), read_table(), commute_relax(), dong_table(), _minmax(), score_regions(), tradeoff_suggestions() (+3 more)

### Community 18 - "augment"
Cohesion: 0.25
Nodes (3): augment(), focal_35mm(), save_with_focal()

### Community 20 - "fov.py"
Cohesion: 0.08
Nodes (12): capture(), report(), category_pages(), fetch(), get(), photo_focal(), crop_ratio(), wide_angle_flag() (+4 more)

## Knowledge Gaps
- **8 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SubwayGraph` connect `pandas` to `pandas`?**
  _High betweenness centrality (0.044) - this node is a cross-community bridge._
- **Are the 7 inferred relationships involving `SubwayGraph` (e.g. with `다음 할 일` and `TransitGraph`) actually correct?**
  _`SubwayGraph` has 7 INFERRED edges - model-reasoned connections that need verification._
- **Should `test_commons.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06382978723404255 - nodes in this community are weakly interconnected._
- **Why does `다음 할 일` connect `pandas` to `pandas`?**
  _High betweenness centrality (0.031) - this node is a cross-community bridge._
- **Should `AI 자취방 추천 서비스 — 제안서 초안 (팀 KKC)` be split into smaller, more focused modules?**
  _Cohesion score 0.10526315789473684 - nodes in this community are weakly interconnected._
- **Should `pandas` be split into smaller, more focused modules?**
  _Cohesion score 0.05359831376091539 - nodes in this community are weakly interconnected._
- **Should `pandas` be split into smaller, more focused modules?**
  _Cohesion score 0.08461538461538462 - nodes in this community are weakly interconnected._