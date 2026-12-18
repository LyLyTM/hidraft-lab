# Ghi chú mô hình hidraft-lab

## Nguồn
- HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV,
  arXiv:2612.14420, nộp 09/12/2026. Abstract đối chiếu trực tiếp 19/12/2026:
  acceptance length giảm tới 43% ở 256K; attention target mỗi vòng verify
  chọn page xa cho drafter sliding-window; page chưa chọn ở host DRAM, fetch
  song song lúc verify; decode tới 2,6× so sliding-window; DFlash2 speedup
  2,82→4,04×; DSpark +45% ở 256K; 2,2× request so GPU-resident selection.

## Giả định mô hình (và chỗ nó có thể sai)
- Độ liên quan page xa theo Zipf trên thứ hạng needle; captured = khối
  lượng liên quan trên page nhìn thấy. Attention thật không phải phân phối
  "tín hiệu" duy nhất — nhiều head/layer, page quan trọng cho head này vô
  ích cho head khác; selection gộp có thể captured thấp hơn mô hình.
- α tuyến tính theo (1−captured)·f_xa, hiệu chuẩn drop=0,35 để sliding mất
  ~43% length. Quan hệ thật có thể phi tuyến (thiếu một needle then chốt
  sụp acceptance hơn thiếu khối lượng tương đương rải rác).
- Needle trôi bằng topic jump (page top-64 đổi chỗ ngẫu nhiên). Drift thật
  theo cấu trúc văn bản (đoạn mới nhắc lại đoạn cũ) có tương quan, selection
  trễ có thể tốt hơn mô hình này; ngược lại chuyển chủ đề đột ngột tệ hơn.
- Chi phí draft tuyến tính theo page nhìn thấy; verify cố định. Kernel thật
  có chi phí cố định, batching, và draft song song (block) làm draft rẻ hơn
  tương đối — gain 1,24× ở đây thấp hơn 2,6× của bài báo một phần vì vậy.
- Fetch chỉ tính churn (page mới vào tập chọn); page bị loại không tốn gì,
  không tính tranh chấp băng thông với verify/weight loading, không tính
  độ trễ khởi động transfer.
- Request đồng thời tỉ lệ nghịch page resident; bỏ qua fragmentation,
  KV của target (dùng chung), và batching làm verify dài hơn (fetch dễ ẩn
  hơn khi batch lớn).

## Hướng v0.2
- Selection theo head: mỗi head một profile needle, ngân sách chia/gộp,
  đo captured khi gộp max/mean qua head.
- Cache resident lớn hơn ngân sách đọc (giữ page cũ dự phòng, LRU theo
  điểm attention) — churn giảm bao nhiêu, captured tăng bao nhiêu.
- Prefetch dự đoán: chọn page cho vòng t+2 từ attention vòng t, đánh đổi
  trễ lấy overlap dài hơn.
- f_xa và Zipf s theo loại workload (QA needle, code, tổng hợp đa đoạn)
  thay vì quét độc lập; tương quan s thấp + f_xa cao là vùng chết.
- Draft block song song (γ token một lượt) + chi phí draft phi tuyến.
