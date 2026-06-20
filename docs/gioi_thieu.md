---
sidebar_position: 1
sidebar_label: 'Giới thiệu'
---

# Giới thiệu

> [!NOTE]
> 📖 **Bản dịch Tiếng Việt**
> Tài liệu này là bản dịch tiếng Việt của **"The Smol Training Playbook: The Secrets to Building World-Class LLMs"** được xuất bản bởi Hugging Face. Bản gốc tiếng Anh có tại [huggingface.co](https://huggingfacetb-smol-training-playbook.hf.space/). Các thuật ngữ kỹ thuật quan trọng được giữ nguyên tiếng Anh kèm giải thích tiếng Việt khi xuất hiện lần đầu.

> *Một hành trình thực tế xuyên suốt những thách thức, quyết định, và thực tế lộn xộn đằng sau việc huấn luyện các mô hình ngôn ngữ đạt đẳng cấp thế giới.*

### Tác giả

- [Loubna Ben Allal](https://huggingface.co/loubnabnl)
- [Lewis Tunstall](https://huggingface.co/lewtun)
- [Nouamane Tazi](https://huggingface.co/nouamanetazi)
- [Elie Bakouch](https://huggingface.co/eliebak)
- [Ed Beeching](https://huggingface.co/edbeeching)
- [Carlos Miguel Patiño](https://huggingface.co/cmpatino)
- [Clémentine Fourrier](https://huggingface.co/clefourrier)
- [Thibaud Frere](https://huggingface.co/tfrere)
- [Anton Lozhkov](https://huggingface.co/anton-l)
- [Colin Raffel](https://huggingface.co/craffel)
- [Leandro von Werra](https://huggingface.co/lvwerra)
- [Thomas Wolf](https://huggingface.co/thomwolf)

**Liên kết:** [Hugging Face](https://huggingface.co) · **Ngày xuất bản:** 30 tháng 10, 2025

---

## Thực sự cần gì để huấn luyện một LLM hiệu suất cao?

**Thời gian đọc:** 2–4 ngày.

Các bài báo nghiên cứu khiến mọi thứ trông có vẻ đơn giản: lựa chọn kiến trúc chiến lược, tập dữ liệu được tuyển chọn cẩn thận, và đủ tài nguyên tính toán. Kết quả được trình bày bóng bẩy, các ablation được sắp xếp gọn gàng, mọi quyết định đều có vẻ hiển nhiên khi nhìn lại. Nhưng những báo cáo đó chỉ kể những gì đã thành công — chúng không nắm bắt được những phiên debug dataloader lúc 2 giờ sáng, những đợt loss đột ngột tăng vọt, hay lỗi tensor parallelism tinh vi âm thầm phá hoại cả quá trình huấn luyện. Thực tế lộn xộn hơn, lặp đi lặp lại hơn, và đầy những quyết định không bao giờ xuất hiện trong bài báo cuối cùng.

Hãy cùng chúng tôi nhìn vào hậu trường của việc huấn luyện [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B), một **mô hình suy luận đa ngôn ngữ 3 tỷ tham số** được huấn luyện trên **11 nghìn tỷ (11T) token**. Đây không phải là một hướng dẫn bình thường — đây là câu chuyện về một mạng nhện các quyết định, khám phá, và những ngõ cụt dẫn đến hiểu biết thực sự về những gì cần thiết để xây dựng mô hình ngôn ngữ đẳng cấp thế giới.

Đây cũng là **tác phẩm cuối cùng** trong chuỗi bài viết dài về huấn luyện mô hình của chúng tôi. Chúng tôi đã đi qua:

- **[FineWeb](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1)** — Xây dựng tập dữ liệu ở quy mô lớn
- **[The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)** — Điều phối hàng nghìn GPU hoạt động đồng bộ
- **[The LLM Evaluation Guidebook](https://github.com/huggingface/evaluation-guidebook)** — Lựa chọn phương pháp đánh giá tốt nhất ở mỗi bước

Giờ đây, chúng tôi kết hợp tất cả lại để xây dựng một mô hình AI mạnh mẽ. Chúng tôi sẽ dẫn bạn qua toàn bộ hành trình — không chỉ công thức cuối cùng đã thành công, mà còn cả những thất bại, sự cố hạ tầng, và quy trình debug đã định hình mọi quyết định. Bạn sẽ thấy:

- Tại sao những ablation đầy hứa hẹn ở quy mô nhỏ đôi khi không chuyển hóa được ở quy mô lớn
- Tại sao chúng tôi phải khởi động lại hoàn toàn sau 1T token
- Cách chúng tôi cân bằng các mục tiêu cạnh tranh giữa đa ngôn ngữ, toán học và lập trình mà không đánh đổi hiệu suất tiếng Anh
- Và cuối cùng, cách chúng tôi post-train một mô hình suy luận lai

Chúng tôi cố gắng không chỉ liệt kê những gì đã làm mà kể thành một câu chuyện có tổ chức về cuộc phiêu lưu của mình. Hãy xem tài liệu này như hướng dẫn cho bất kỳ ai đang muốn đi từ *"chúng tôi có tập dữ liệu tuyệt vời và GPU"* đến *"chúng tôi đã xây dựng một mô hình thực sự mạnh."*

---

## Cách Đọc Hướng Dẫn Này

Bạn không cần đọc từ đầu đến cuối — và thực ra nó quá dài để đọc hết trong một lần. Nội dung được chia thành các phần riêng biệt, mỗi phần đều có thể đọc độc lập:

```mermaid
graph LR
    A["🧭 La bàn Huấn luyện"] --> B["🔬 Pretraining"]
    B --> C["🎯 Post-training"]
    C --> D["🖥️ Hạ tầng"]

    style A fill:#e8f4f8,stroke:#2196F3
    style B fill:#fff3e0,stroke:#FF9800
    style C fill:#e8f5e9,stroke:#4CAF50
    style D fill:#fce4ec,stroke:#E91E63
```

### 🧭 La bàn Huấn luyện
Thảo luận chiến lược về việc có nên tự pretrain mô hình hay không. Chúng tôi sẽ đưa bạn qua những câu hỏi cơ bản cần tự hỏi trước khi đốt hết ngân sách, và cách suy nghĩ có hệ thống qua quá trình ra quyết định. Nếu bạn muốn nhảy thẳng vào kỹ thuật, hoàn toàn ổn.

### 🔬 Pretraining
Các phần tiếp theo bao gồm mọi thứ bạn cần để xây dựng công thức pretraining vững chắc: cách chạy ablation, chọn phương pháp đánh giá, trộn nguồn dữ liệu, đưa ra lựa chọn kiến trúc, tinh chỉnh siêu tham số, và chịu đựng cuộc marathon huấn luyện. Phần này cũng hữu ích nếu bạn quan tâm đến **continued pretraining** (mid-training) thay vì train từ đầu.

### 🎯 Post-training
Bạn sẽ học các kỹ thuật cần thiết để khai thác tối đa mô hình pretrained. Chúng tôi bao quát toàn bộ quy trình post-training: bắt đầu với **SFT** (Supervised Fine-Tuning), **DPO** (Direct Preference Optimization), và **GRPO** (Group Relative Policy Optimization), cùng nghệ thuật đen tối của model merging.

### 🖥️ Hạ tầng
Nếu pretraining là chiếc bánh và post-training là lớp kem phủ, thì hạ tầng là **chiếc lò công nghiệp**. Không có nó, không gì xảy ra cả — và nếu nó hỏng, buổi nướng bánh vui vẻ biến thành mối nguy cháy nổ. Phần này đi qua bố cục GPU, mô hình giao tiếp giữa các thành phần, và cách xác định cũng như khắc phục các điểm nghẽn.

---

Vậy chúng ta bắt đầu từ đâu? **Hãy chọn phần mà bạn thấy thú vị nhất và bắt đầu thôi!**

Nếu bạn có câu hỏi hoặc nhận xét, hãy mở một cuộc thảo luận trên [tab Cộng đồng](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook/discussions)!
