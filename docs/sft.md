---
sidebar_position: 10
sidebar_label: "SFT: Tinh chỉnh có Giám sát"
---

# SFT: Tinh chỉnh có Giám sát

## Tại sao (hầu hết) mọi pipeline post-training đều bắt đầu bằng SFT

Nếu bạn dành thời gian trên X dạo này, bạn có thể nghĩ Reinforcement Learning (RL) là trò chơi duy nhất. Mỗi ngày mang đến những viết tắt mới, tinh chỉnh thuật toán, và tranh luận nảy lửa về việc liệu RL có thể khơi gợi khả năng mới hay không.

Như chúng ta sẽ thấy, RL thực sự hoạt động, nhưng đi kèm với nhiều đánh đổi thực tế.

Một điều không thay đổi: **hầu hết mọi pipeline post-training hiệu quả vẫn bắt đầu bằng SFT.** Lý do rất đơn giản:

- **Rẻ:** SFT yêu cầu compute khiêm tốn so với RL. Bạn thường có thể đạt được cải thiện đáng kể mà không cần đốt cháy tài nguyên, và trong thời gian ngắn hơn nhiều so với RL.
- **Ổn định:** Không giống RL — vốn nổi tiếng nhạy cảm với thiết kế reward và hyperparameter — SFT "cứ chạy là được."
- **Đúng baseline:** Một checkpoint SFT tốt thường mang lại phần lớn cải thiện bạn cần. Nó giúp các phương pháp sau như DPO hoặc RLHF hiệu quả hơn đáng kể.

> [!NOTE]
> Ở môi trường frontier, lý do thông thường để bắt đầu với SFT không phải lúc nào cũng áp dụng. Không có mô hình mạnh hơn để distill, và dữ liệu gán nhãn từ con người quá nhiễu cho các hành vi phức tạp như suy luận chuỗi tư duy dài. Đó là lý do DeepSeek bỏ qua SFT và đi thẳng vào RL với R1-Zero. Nhưng nếu bạn đang ở chế độ đó, có lẽ bạn không cần đọc bài này.

## Chọn Base Model

Khi chọn base model cho post-training, một số chiều thực tế quan trọng nhất:

| Yếu tố | Mô tả |
|---------|-------|
| **Kích thước mô hình** | Mô hình lớn hơn tổng quát hóa tốt hơn, thường với ít mẫu hơn. Chọn kích thước phù hợp với cách triển khai. |
| **Kiến trúc (MoE vs. dense)** | MoE kích hoạt tập con tham số mỗi token — tốt cho phục vụ quy mô lớn nhưng khó fine-tune hơn. Dense đơn giản hơn và thường vượt trội ở quy mô nhỏ. |
| **Track record post-training** | Benchmark hữu ích, nhưng tốt hơn nữa nếu base model đã sinh ra nhiều mô hình post-trained mạnh được cộng đồng ưa chuộng. |

> [!TIP]
> Theo kinh nghiệm của chúng tôi, base model từ **Qwen, Mistral, và DeepSeek** dễ post-train nhất. Qwen là lựa chọn rõ ràng vì mỗi series thường bao phủ phạm vi tham số rộng (Qwen3 từ 0.6B đến 235B!).

## Huấn luyện Baseline đơn giản

Với SFT, một baseline tốt cần: huấn luyện nhanh, tập trung vào kỹ năng cốt lõi, và dễ mở rộng thêm dữ liệu khi cần. Chọn dataset cho baseline ban đầu đòi hỏi một chút "gu" và sự quen thuộc với những dataset có chất lượng cao.

**Tránh over-index vào dataset công khai báo cáo điểm cao trên benchmark học thuật** — thay vào đó hãy tập trung vào những dataset đã được dùng để huấn luyện các mô hình xuất sắc, như [OpenHermes](https://huggingface.co/datasets/teknium/OpenHermes-2.5).

Ví dụ, khi phát triển SmolLM, ban đầu chúng tôi chạy SFT trên [WebInstruct](https://huggingface.co/datasets/TIGER-Lab/WebInstructFull) — một dataset tuyệt vời trên giấy. Tuy nhiên, trong quá trình thử nghiệm, chúng tôi phát hiện nó quá thiên về khoa học — mô hình phản hồi bằng phương trình cho những lời chào đơn giản như "Bạn khỏe không?"

> [!IMPORTANT]
> Việc sử dụng vibe testing để phát hiện quirk trong dữ liệu huấn luyện là chủ đề lặp đi lặp lại trong chương này — đừng đánh giá thấp sức mạnh của việc đơn giản *trò chuyện với mô hình!*

Với SmolLM3, chúng tôi chọn một tập nhỏ dataset nhắm đến khả năng suy luận, tuân thủ chỉ thị và tính dễ điều khiển. Huấn luyện mô hình suy luận lai phức tạp hơn SFT thông thường vì bạn không thể chỉ trộn dữ liệu. Bạn cần *ghép cặp* dữ liệu giữa các chế độ, mỗi mẫu phải chỉ rõ liệu mô hình nên tham gia suy luận mở rộng hay đưa câu trả lời ngắn gọn.

> [!TIP]
> Hãy cân bằng hỗn hợp dữ liệu theo **số lượng token**, không phải số lượng mẫu: ví dụ, dataset s1k-1.1 chiếm ~1% tổng số mẫu nhưng chiếm ~11% tổng số token do phản hồi suy luận dài.

## Chọn Chat Template phù hợp

Không có giải pháp vạn năng cho chat template. Một số câu hỏi đáng xem xét:

| Câu hỏi | Giải thích |
|----------|------------|
| Người dùng có tùy chỉnh system role không? | Template cần xử lý system prompt tùy chỉnh (ví dụ: "hãy giả làm cướp biển"). |
| Mô hình cần tool calling không? | Template cần hỗ trợ structured output cho tool calls. |
| Đây có phải reasoning model không? | Cần hỗ trợ `<think>...</think>` để tách "suy nghĩ" khỏi câu trả lời cuối cùng. |
| Có hoạt động với inference engine không? | vLLM và SGLang có parser chuyên dụng cho reasoning và tools — tương thích sẽ tiết kiệm nhiều đau đầu. |

### So sánh Chat Template phổ biến

Trong hầu hết trường hợp, **ChatML** hoặc template của Qwen là nơi tuyệt vời để bắt đầu. Với SmolLM3, chúng tôi cần template cho khả năng suy luận lai và nhận thấy Qwen3 đạt cân bằng tốt. Tuy nhiên, có một điểm cần lưu ý: nội dung suy luận bị loại bỏ cho tất cả các lượt trừ lượt cuối trong hội thoại. Mặc dù điều này hợp lý cho inference (tránh bùng nổ context), chúng tôi kết luận rằng cho huấn luyện, việc **giữ lại các token suy luận qua tất cả các lượt** rất quan trọng.

Vì vậy, chúng tôi tự tạo chat template với các tính năng:

- System prompt có cấu trúc, tương tự Llama 3
- Hỗ trợ [code agents](https://huggingface.co/learn/agents-course/en/unit2/smolagents/code_agents) — thực thi Python code thay vì JSON tool calls
- Kiểm soát rõ ràng chế độ suy luận qua system message

```mermaid
flowchart LR
    subgraph Turn1 ["Lượt 1"]
        T1_Input["INPUT"]
        T1_Output["OUTPUT"]
    end
    subgraph Turn2 ["Lượt 2"]
        T2_Input["INPUT"]
        T2_Output["OUTPUT"]
    end
    subgraph Turn3 ["Lượt 3"]
        T3_Input["INPUT"]
        Reasoning["REASONING"]
        T3_Output["OUTPUT"]
        Truncated["TRUNCATED ✂️"]
    end
    T1_Input --> T2_Input
    T1_Output --> T2_Input
    T2_Input --> T3_Input
    T2_Output --> T3_Input
    T3_Input --> Reasoning
    Reasoning --> T3_Output
    T3_Output -->|"CONTEXT WINDOW"| Truncated
```

## Baby Baselines: Xác thực Chat Template

Trước khi đi sâu vào tối ưu hóa, cần thiết lập "baby baselines" — không nhằm đạt SOTA mà nhằm **xác thực chat template hoạt động đúng** và hyperparameter ban đầu tạo ra quá trình huấn luyện ổn định.

Những điều cần cân nhắc khi huấn luyện SFT baseline:

1. **Full fine-tuning hay LoRA/QLoRA?** — LoRA có thể sánh ngang FullFT trong một số điều kiện.
2. **Loại parallelism nào?** — Mô hình nhỏ/LoRA dùng data parallelism là đủ. Lớn hơn: cần FSDP2 hoặc DeepSpeed ZeRO-3. Long context: dùng context parallelism.
3. **Dùng kernel hiệu quả** — FlashAttention và Liger nếu phần cứng hỗ trợ.
4. **Mask loss** — chỉ huấn luyện trên token của assistant bằng `{% generation %}`.
5. **Tune learning rate** — yếu tố quan trọng nhất sau dữ liệu.
6. **Pack training samples** — tăng tốc đáng kể.

Cho baseline đầu tiên, chúng tôi so sánh ba hỗn hợp dữ liệu:

| Mixture | Mô tả |
|---------|-------|
| **Instruct** | Huấn luyện trên mẫu non-reasoning |
| **Thinking** | Huấn luyện trên mẫu reasoning |
| **Hybrid** | Huấn luyện trên tất cả mẫu |

Cho mỗi mixture, chạy SFT trên SmolLM3-3B-Base với FullFT, learning rate 1e-5, effective batch size 128, train 1 epoch. Kết quả cho thấy hybrid model thể hiện kiểu "bộ não chia tách" — hỗn hợp dữ liệu cho một chế độ suy luận ít ảnh hưởng đến chế độ kia.

## Vibe-Test Baseline của bạn

Mặc dù đánh giá trông ổn, khi chúng tôi thử bắt mô hình hoạt động trong các persona khác nhau (ví dụ: như cướp biển), nó liên tục **bỏ qua mọi thứ trong system message**.

Sau khi tìm hiểu, nguyên nhân là cách định dạng dữ liệu:

```python
# BUG: custom_instructions được set thành None!
{
    "messages": [...],
    "chat_template_kwargs": {
        "custom_instructions": None,  # 🐛 Đây là bug!
        "enable_thinking": False,
        "python_tools": None,
        "xml_tools": None,
    },
}
```

Lỗi trong code xử lý đã thiết lập `custom_instructions` thành `None`, loại bỏ system message khỏi **mọi mẫu huấn luyện**! Thay vì nhận persona tùy chỉnh, mô hình luôn nhận system prompt mặc định của SmolLM3.

```python
# Khi custom_instructions = None, mô hình nhận system prompt mặc định
chat_template_kwargs = {"custom_instructions": None, "enable_thinking": False}
rendered_input = tok.apply_chat_template(messages, tokenize=False, **chat_template_kwargs)
# Output:
# <|im_start|>system
# ...
# Custom Instructions
# You are a helpful AI assistant named SmolLM, trained by Hugging Face.
# <--- Luôn là default, bất kể persona nào!
```

> [!CAUTION]
> **Luôn luôn vibe-test mô hình của bạn, ngay cả khi đánh giá trông ổn.** Thường xuyên hơn không, bạn sẽ phát hiện bug tinh vi trong dữ liệu huấn luyện. Sửa bug này không ảnh hưởng đến đánh giá, nhưng giúp chúng tôi tự tin rằng chat template và định dạng dataset hoạt động đúng.

## Nhắm vào Năng lực Cụ thể (Dataset IFThink)

Trong quá trình phát triển [Open-R1](https://github.com/huggingface/open-r1), chúng tôi nhận thấy rằng huấn luyện base model hoàn toàn trên dữ liệu suy luận đơn lượt sẽ **không tổng quát hóa sang suy luận đa lượt.**

Kết quả từ hybrid baseline cho thấy mô hình thất bại trong việc kích hoạt chế độ suy luận sau lượt đầu tiên.

Để sửa điều này, chúng tôi xây dựng dataset mới gọi là **IFThink**. Dựa trên pipeline Multi-IF, sử dụng chỉ thị đơn lượt từ Tulu 3 và mở rộng thành trao đổi đa lượt bằng Qwen3-32B:

```mermaid
flowchart TD
    IFEval["Tulu 3 IF dataset"]
    InstructionTypes["Tập loại chỉ thị"]
    SingleTurn["Prompt đơn lượt"]
    LLM1["Sinh chỉ thị với Qwen3-32B"]
    subgraph Turns ["Prompt đa lượt"]
        Turn1["Prompt @ lượt 1"]
        Turn2["Prompt @ lượt 2"]
        Turn3["Prompt @ lượt 3"]
    end
    MultiTurn["Sinh reasoning traces với Qwen3-32B"]
    IFThink["IFThink Dataset"]

    IFEval --> SingleTurn
    IFEval --> InstructionTypes
    SingleTurn --> Turn1
    InstructionTypes --> LLM1
    LLM1 --> Turn2
    LLM1 --> Turn3
    Turn1 --> MultiTurn
    Turn2 --> MultiTurn
    Turn3 --> MultiTurn
    MultiTurn --> IFThink
```

Đưa dữ liệu này vào baseline mix tạo ra **cải thiện đáng kể**: mô hình duy trì nhất quán qua các lượt, tuân thủ chỉ thị, và sử dụng chat template đúng cách.

## Hyperparameter nào Thực sự Quan trọng

Trong SFT, chỉ có vài hyperparameter thực sự quan trọng: **learning rate, batch size, và packing** quyết định gần như mọi thứ về hiệu quả huấn luyện và khả năng tổng quát hóa.

### Masking User Turns với `{% generation %}`

Một lựa chọn thiết kế tinh tế là **có nên mask các lượt của user hay không**. Nếu huấn luyện mô hình dự đoán tất cả token, nó thực sự học autocomplete câu hỏi của user thay vì tập trung vào tạo ra phản hồi assistant chất lượng cao.

Trong TRL, masking được áp dụng cho chat template để trả về mask cho các token của assistant. Trong thực tế, điều này sử dụng keyword `{% generation %}`:

```jinja
{%- for message in messages -%}
    {%- if message.role == "user" -%}
        {{ "<|im_start|>" + message.role + "\n" + message.content + "<|im_end|>\n" }}
    {%- elif message.role == "assistant" -%}
        {% generation %}
        {{ "<|im_start|>assistant" + "\n" + message.content + "<|im_end|>\n" }}
        {% endgeneration %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{ "<|im_start|>assistant\n" }}
{%- endif %}
```

Khi `apply_chat_template()` được sử dụng với `return_assistant_tokens_mask=True`, chat template sẽ chỉ ra phần nào của hội thoại cần được mask:

```python
rendered_input = tok.apply_chat_template(
    messages,
    chat_template=chat_template,
    return_assistant_tokens_mask=True,
    return_dict=True
)
# assistant_masks: [0, 0, ..., 0, 1, 1, ..., 1]
#                   ^user tokens^  ^assistant tokens^
```

Trong thực tế, masking không có tác động lớn trên đánh giá downstream trong hầu hết trường hợp, chỉ cải thiện vài điểm. Với SmolLM3, nó có tác động lớn nhất trên **IFEval** — có thể vì mô hình ít có xu hướng nhắc lại prompt và tuân thủ các ràng buộc chặt chẽ hơn.

### Pack hay Không Pack? (Tăng tốc 3-5×)

**Sequence packing** tạo ra sự khác biệt lớn về hiệu quả huấn luyện. Trong SFT, hầu hết dataset chứa mẫu có độ dài biến thiên, dẫn đến nhiều padding token lãng phí tài nguyên tính toán.

Packing giải quyết vấn đề này bằng cách ghép nối nhiều chuỗi lại cho đến khi đạt độ dài token tối đa. TRL sử dụng chiến lược **"best-fit decreasing"**, trong đó thứ tự chuỗi được ghép xác định bởi độ dài.

**So sánh hiệu năng:**

| Metric | Không Packing | Có Packing | Cải thiện |
|--------|--------------|------------|-----------|
| Throughput | Baseline | 3-5× nhanh hơn | ✅ Đáng kể |
| Tokens/batch | Tuyến tính theo batch size | Lên đến 33× nhiều hơn | ✅ Rất lớn |
| Gradient updates | Nhiều hơn | Ít hơn (có thể ảnh hưởng dynamics) | ⚠️ Cân nhắc |
| IFEval | Tốt | Có thể giảm ở batch size lớn | ⚠️ Monitor |

> [!TIP]
> Với SFT quy mô lớn, dataset khổng lồ, packing **hầu như luôn có lợi** vì tiết kiệm compute vượt trội hơn bất kỳ khác biệt nhỏ nào. Với dataset nhỏ hơn hoặc đa dạng hơn, cân nhắc tắt packing. Chiến lược tốt nhất là **thực nghiệm**: bắt đầu với packing, monitor cả throughput và downstream eval, và điều chỉnh.

### Tinh chỉnh Learning Rate

Trong SFT, learning rate tối ưu thường **nhỏ hơn một bậc (hoặc hơn)** so với learning rate dùng trong pretraining. Điều này bởi vì chúng ta khởi tạo từ mô hình với biểu diễn phong phú, và cập nhật quá mạnh có thể dẫn đến **catastrophic forgetting**.

Kết quả thí nghiệm cho thấy learning rate nhỏ **3e-6 hoặc 1e-5** cho hiệu suất tổng thể tốt hơn giá trị lớn:

| Learning Rate | Kết quả tổng quát | AIME25 | Ghi chú |
|---------------|-------------------|--------|---------|
| 1e-6 | Tốt | Tốt | Bảo thủ |
| 3e-6 | ✅ Tốt nhất | ✅ Tốt nhất | Khuyến nghị |
| 1e-5 | Tốt | Tốt | Mặc định an toàn |
| 3e-5 | Giảm | Giảm rõ rệt | Quá cao |
| 1e-4 | Kém | Giảm đáng kể | Tránh |

> [!TIP]
> Khi chọn dải learning rate, bắt đầu với `[1e-6, 3e-6, 1e-5, 3e-5, 1e-4]`. Dải này bao phủ hai bậc magnitude và cho phép bạn tinh chỉnh thêm trong vùng tốt nhất.

### Mở rộng Số Epoch

Trong ablation, chúng tôi thường train 1 epoch để lặp lại nhanh. Khi đã xác định data mixture tốt và tune learning rate, bước tiếp theo là tăng số epoch.

Ví dụ, lấy baseline data mixture và train 5 epoch, có thể **vắt thêm vài điểm phần trăm** hiệu suất. Với LiveCodeBench v4 ở chế độ extended thinking, hiệu suất **gần gấp đôi** so với 1 epoch!

## Tăng cường Reasoning qua Continued Pretraining (Mid-training)

**Continued pretraining** — hay *mid-training* — có nghĩa là lấy base model và huấn luyện thêm trên lượng lớn token chuyên biệt **trước khi** làm SFT.
Mid-training hữu ích khi năng lực mục tiêu cho SFT chia sẻ kỹ năng cốt lõi chung, như coding hoặc reasoning. Trong thực tế, điều này dịch chuyển mô hình về phân phối hỗ trợ reasoning tốt hơn.

Cách tiếp cận này bắt nguồn từ **ULMFit** (Howard & Ruder, 2018), mở đường cho pipeline ba giai đoạn:

```mermaid
flowchart LR
    A["General Pretraining"] --> B["Mid-training<br/>(domain-specific)"]
    B --> C["Post-training<br/>(SFT/RL)"]
    style A fill:#e3f2fd
    style B fill:#fef3c7
    style C fill:#d1f2eb
```

### Dataset cho Mid-training

Chúng tôi có ba ứng viên chính:

| Dataset | Số mẫu | Tokens | Nguồn |
|---------|--------|--------|-------|
| Mixture of Thoughts | 350k | — | Distill từ DeepSeek-R1 |
| Llama-Nemotron-Post-Training | ~3.64M | ~18.7B | Distill từ nhiều mô hình (lọc DeepSeek-R1) |
| OpenThoughts3-1.2M | 1.2M | ~16.5B | Distill từ QwQ-32B |

### Bí ẩn GPU cháy 🔥

Chạy các thí nghiệm này trở thành thách thức bất ngờ: GPU cũ bị throttle (giảm tốc) dẫn đến lỗi phần cứng và buộc phải restart liên tục. Khi chuyển sang data parallelism, loss lại khác biệt đáng kể!

Nguyên nhân: bug với data parallelism trong Hugging Face Accelerate — trọng số và gradient được lưu ở precision gốc (BF16), dẫn đến **bất ổn số học và mất độ chính xác gradient** trong accumulation và optimization.

> [!WARNING]
> Lưu checkpoint thường xuyên trong quá trình huấn luyện và push lên remote storage (ví dụ: Hugging Face Hub). Cũng cần đảm bảo framework huấn luyện robust với lỗi và có khả năng tự restart.

### Kết quả Mid-training

Kết hợp dataset NVIDIA và OpenThoughts cho hiệu suất tốt nhất. Hiệu ứng sử dụng mid-trained reasoning model thay vì pretrained model là **ấn tượng**:

| Benchmark | Không Mid-training | Có Mid-training | Thay đổi |
|-----------|-------------------|-----------------|----------|
| AIME25 (thinking) | Baseline | ~3× baseline | 🚀 Gần gấp ba |
| LiveCodeBench v4 (thinking) | Baseline | ~3× baseline | 🚀 Gần gấp ba |
| GPQA-D (thinking) | Baseline | +10 điểm | ✅ Đáng kể |
| Reasoning benchmarks (no_think) | Baseline | +4-6 điểm | ✅ Bất ngờ tốt |

> [!IMPORTANT]
> **Mid-training tỏa sáng khi mô hình cần học kỹ năng cốt lõi mới.** Nó ít hữu ích khi base model đã có kỹ năng đó hoặc khi bạn đang cố khơi gợi năng lực nông cạn như phong cách hoặc chit-chat. Trong những trường hợp đó, phân bổ compute cho preference optimization hoặc RL sẽ hiệu quả hơn.
