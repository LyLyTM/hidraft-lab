# hidraft-lab

Mô phỏng cơ chế **HiDraft — Long Context Speculative Decoding with
Hierarchical Drafter KV** ([arXiv:2612.14420](https://arxiv.org/abs/2612.14420),
nộp 09/12/2026): drafter sliding-window bị giới hạn bộ nhớ/thời gian draft ở
ngữ cảnh dài nhưng không đọc được ngữ cảnh xa, acceptance length giảm tới
43% ở 256K token. HiDraft (training-free, lossless) dùng attention của
target trong mỗi vòng verify để chọn các page ngữ cảnh xa cho drafter đọc;
page chưa chọn nằm ở host DRAM, page được chọn được fetch song song lúc
verify chạy. Bài báo: decode tới 2,6× so sliding-window, DFlash2 speedup
2,82→4,04×, DSpark nhanh hơn 45% ở 256K, phục vụ 2,2× request so chọn page
GPU-resident ở độ trễ bước gần bằng window.

Repo đo các trục quyết định cơ chế có đáng hay không — độ tập trung needle,
ngân sách page, nhiễu/trễ của selection, fetch có thật sự ẩn sau verify
không, và bộ nhớ/request — bằng mô hình tổng hợp: 1.024 page xa (tương
đương ~256K token, page 256 token), độ liên quan Zipf s=1,1 trên thứ hạng
needle trôi theo vòng (topic jump), 55% tín hiệu token tiếp theo nằm ở page
xa, acceptance α = α_full − drop·f_xa·(1−captured) hiệu chuẩn để sliding
mất ~43% acceptance length như bài báo, chain γ=8, ngân sách B=32 page,
selection từ attention vòng trước (lag=1) có nhiễu lognormal σ=0,6, chi phí
draft theo số page nhìn thấy, fetch page mới (churn) chỉ lộ phần vượt thời
gian verify. Python thuần, không phụ thuộc.

## Kết quả chính (benchmark 10 bảng, ~25 giây)

Mặc định: 1.024 page xa, B=32, γ=8, α_full=0,85.

- **Selection của target gần oracle, random/recency vô dụng**: captured
  (tỉ lệ khối lượng liên quan xa nằm trên page được chọn) hidraft 0,571 so
  oracle 0,631, random 0,031, recency 0,029. Acceptance length: sliding
  2,853 (mất **44,3%** so full 5,123 — đúng cỡ 43% của bài báo), hidraft
  3,906, oracle 4,047, full 5,123. Token/thời gian: hidraft 2,881 =
  **1,24× sliding** và **2,99× drafter full-attention** (full thắng độ dài
  nhưng draft phải quét 1.056 page mỗi vòng). Bài báo tới 2,6× so sliding —
  mô hình này chỉ đạt 1,24× ở hiệu chuẩn mặc định; muốn 2,6× cần f_xa lớn
  hơn hẳn hoặc draft rẻ hơn tương đối (xem bảng 8).
- **Ngân sách page có điểm ngọt rõ**: B=2 đã captured 0,214 (length 3,190),
  B=16 captured 0,485, **B=32 tối ưu token/thời gian 2,882**, B=64 captured
  0,654 nhưng token/thời gian giảm còn 2,768, B=256 captured 0,817 mà
  token/thời gian chỉ 2,016 — page biên mua acceptance rẻ hơn chi phí draft
  quét chúng. Churn tăng gần tuyến tính theo B (11,0 page/vòng ở B=32,
  79,4 ở B=256) vì nhiễu selection làm tập chọn dao động.
- **Điều kiện tiên quyết là needle tập trung**: Zipf s=0 (liên quan đều)
  captured chỉ 0,031 = B/N, hidraft vô ích; s=0,5 captured 0,123; s=1,1
  0,571; s=1,5 0,819; s=2,0 0,911. HiDraft chỉ thắng khi attention của
  target thật sự dồn vào ít page xa — đúng giả định ngầm của bài báo, và là
  thứ sụp đổ trên workload liên quan phẳng (tổng hợp nhiều đoạn đều nhau).
- **Nhiễu selection rẻ, trễ selection đắt**: σ 0→1,0 captured chỉ
  0,591→0,539, σ=2,5 mới sụp 0,311 (needle recall 0,924→0,684). Nhưng
  selection luôn trễ ít nhất 1 vòng (chọn lúc verify vòng trước): với drift
  topic mặc định, lag 0→1 captured 0,611→0,572, lag=8 còn 0,358; drift mạnh
  (0,3) lag=1 đã 0,491, lag=8 0,128. Tốc độ đổi chủ đề của ngữ cảnh quyết
  định giá trị selection hơn độ chính xác attention.
- **Fetch ẩn hoàn toàn ở thông số thường, lộ đột ngột khi page to/băng
  thông thấp**: churn ~11 page/vòng, verify 8 ms chứa được 128 page
  2 MB ở 32 GB/s — exposed = 0. Page 8 MB + 8 GB/s: exposed 0,375
  đơn vị verify, token/thời gian 2,884→2,246; 16 MB/8 GB/s còn 1,254;
  32 MB/4 GB/s sụp 0,343. Ngưỡng là churn×page_bytes/bandwidth > verify —
  overlap không phải miễn phí vô điều kiện, nó là một bất đẳng thức.
- **Ngữ cảnh dài hơn: captured mòn logarit, full sụp tuyến tính**: B=32 cố
  định, pages 64→16.384 captured 0,810→0,474, hidraft/sliding
  1,44×→1,17×, trong khi drafter full token/thời gian 3,452→0,077. Lợi thế
  tương đối của HiDraft so sliding mòn dần, nhưng so full-attention thì
  bùng nổ — đúng vị trí bài báo đặt nó.
- **f_xa là biến bậc nhất**: f_xa=0 hidraft *chậm hơn* sliding 0,91× (trả
  chi phí draft/fetch cho tín hiệu không tồn tại); f_xa=0,2 gain 1,03×;
  0,55 gain 1,24×; 1,0 gain 1,46×. γ dài khuếch đại khoảng cách độ dài
  (γ=32: sliding 2,920 bão hòa, hidraft 4,314, full 6,635).
- **Đảo ngược số liệu bài báo**: DFlash2 2,82→4,04× (+43%) nếu thời gian
  vòng không đổi hàm ý acceptance length +43%, tức α 0,775→0,882 ở γ=8
  (0,752→0,833 ở γ=16). Mất 43% length ở α_full=0,85/γ=8 hàm ý α sliding
  0,666. Phục vụ 2,2× request hàm ý bản GPU-resident giữ page gấp 2,2 lần
  hidraft (ví dụ 141 so 64 page) — xa mới tới full 1.056 page như mô hình
  này (tỉ lệ request sẽ là 16,5×), nên baseline của bài báo đã chọn page
  khá gọn, chỉ là giữ chúng trên GPU. DSpark +45% cho drafter full-attention
  hàm ý thời gian vòng giảm 31% nếu length không đổi — draft+fetch phải
  từng chiếm ≥31% thời gian vòng.
- **Lossless là tính chất của verify, không của selection**: output greedy
  luôn là prefix của target bất kể drafter đọc page nào (test khẳng định);
  selection sai chỉ tốn acceptance, không tốn độ đúng.

## Chạy

```bash
python3 -m unittest discover -s tests   # 20 test
python3 benchmarks/bench_hidraft.py     # 10 bảng, ~25 giây
```

## Cấu trúc

- `hidraft_lab/core.py` — profile Zipf, mô hình acceptance/chi phí,
  mô phỏng vòng theo vòng với needle trôi, 6 chiến lược chọn page
  (sliding/full/oracle/hidraft/random/recency), đảo ngược số liệu.
- `tests/test_core.py` — 20 test: profile, công thức length, lossless,
  ngưỡng fetch ẩn, thứ tự chiến lược, ngân sách/nhiễu.
- `benchmarks/bench_hidraft.py` — 10 bảng quét tham số.
- `docs/notes.md` — ghi chú mô hình, giới hạn, hướng v0.2.

## English summary

Simulation of HiDraft (arXiv:2612.14420): a sliding-window drafter loses up
to 43% acceptance length at 256K because it cannot read distant context;
HiDraft lets the target's verification attention select distant KV pages
for the drafter, fetching them from host DRAM overlapped with verification.
In a synthetic Zipf-needle world (1024 distant pages, budget 32, calibrated
so sliding loses 44% length vs full), target-selected pages capture 0.571
of distant relevance vs oracle 0.631 and random 0.031, giving 1.24x decode
vs sliding and 2.99x vs a full-attention drafter. Budget 32 is the
tokens/time optimum; the mechanism needs concentrated needles (flat
relevance makes it useless), selection noise is cheap but selection
staleness under topic drift is expensive, and fetch stays hidden only while
churn x page_bytes / bandwidth < verify time. Inverting the paper: +43%
speedup implies alpha 0.775->0.882 at gamma=8; 2.2x requests implies the
GPU-resident baseline holds only 2.2x HiDraft's pages, far from full KV.
