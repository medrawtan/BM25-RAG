import json
import re

# 假设 client 已经在别处定义并初始化
# from openai import OpenAI
# client = OpenAI(api_key='YOUR_API_KEY', base_url='YOUR_API_BASE_URL')

def structure_medical_report_with_qwen(raw_report_text):
    """
    使用Qwen API将原始病历报告文本结构化为指定的六个字段。

    目标字段：
    - CT:
    - PET-CT:
    - 支气管镜：
    - 病理检查：
    - 过往病史：

    参数:
        raw_report_text (str): 原始的、未结构化的病历报告全文。

    返回:
        dict: 包含结构化信息的字典。
              如果某个部分没有提及，则对应值为 "无"。
    """
    system_prompt = """
    你是一位专业的医学信息整理专家。你的任务是将一份非结构化的中文病历报告，按照指定的类别进行信息提取和整理。

    请仔细阅读以下病历报告，并从中提取信息，填充到以下五个预定义的类别中：
    1. CT:
    2. PET-CT:
    3. 支气管镜：
    4. 病理检查：
    5. 过往病史：

    规则：
    - 你的输出必须是一个严格的JSON对象，只包含上述五个键。
    - 每个键的值应该是字符串。
    - 请将属于该类别的所有相关信息汇总成一段文字，作为该键的值。
    - 如果病历报告中没有提及某个类别的信息，请将该键的值设置为 "无"。
    - 只输出JSON对象本身，不要包含任何额外的解释、前言或后语。

    示例输出格式：
    {
      "CT": "患者一周前检查CT提示右上肺门占位，30*20mm大小，前纵膈条片状，约22*11mm。右肺门及纵隔多发稍饱满淋巴结。",
      "PET-CT": "2025-6-26PET-CT示：1、①右肺上叶支气管开口处软组织肿块，局部沿支气管生长，FDG代谢增高，肺癌考虑；②右肺门、纵隔4R区高代谢肿大淋巴结，倾向转移；余纵隔及左肺门多发淋巴结伴高代谢，倾向炎性增生，建议随诊。",
      "支气管镜": "支气管镜示：右上支气管黏膜浸润，管腔狭窄。余支气管未见明显异常。",
      "病理检查": "病理示鳞癌。",
      "过往病史": "颅脑MRI示双侧大脑半球多发缺血灶。"
    }
    """

    user_prompt = f"请结构化以下病历报告：\n\n{raw_report_text}"

    try:
        completion = client.chat.completions.create(
            model="qwen-plus",  # 根据需要调整模型，如 qwen-max
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,  # 低温度以提高一致性
            max_tokens=1500,  # 根据报告长度适当调整
        )

        response_text = completion.choices[0].message.content.strip()
        print(f"API原始响应: {response_text}") # 调试用，可删除

        # 尝试解析JSON
        try:
            structured_data = json.loads(response_text)
            # 确保所有需要的键都存在，缺失的补"无"
            required_keys = ["CT", "PET-CT", "支气管镜", "病理检查", "过往病史"]
            for key in required_keys:
                if key not in structured_data:
                    structured_data[key] = "无"
            return structured_data
        except json.JSONDecodeError:
            # 如果直接解析失败，尝试提取JSON部分
            json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
            if json_match:
                try:
                    structured_data = json.loads(json_match.group(0))
                    required_keys = ["CT", "PET-CT", "支气管镜", "病理检查", "过往病史"]
                    for key in required_keys:
                        if key not in structured_data:
                            structured_data[key] = "无"
                    return structured_data
                except json.JSONDecodeError:
                    print(f"从API响应中提取的文本无法解析为JSON: {json_match.group(0)}")
                    return {k: "无" for k in ["CT", "PET-CT", "支气管镜", "病理检查", "过往病史"]}
            else:
                print(f"API响应中未找到JSON结构: {response_text}")
                return {k: "无" for k in ["CT", "PET-CT", "支气管镜", "病理检查", "过往病史"]}

    except Exception as e:
        print(f"API调用失败: {e}")
        # 发生异常时，返回默认结构
        return {k: "无" for k in ["CT", "PET-CT", "支气管镜", "病理检查", "过往病史"]}

# --- 使用示例 ---
if __name__ == '__main__':
    # 你的原始病历文本
    report_text = """1.沈如松（男 70）
主诉：检查发现右肺占位一周
现病史：患者一周前检查CT提示右上肺门占位，30*20mm大小，前纵膈条片状，约22*11mm。右肺门及纵隔多发稍饱满淋巴结。支气管镜示：右上支气管黏膜浸润，管腔狭窄。余支气管未见明显异常。病理示鳞癌。颅脑MRI示双侧大脑半球多发缺血灶。来我院就诊，2025-6-26PET-CT示：1、①右肺上叶支气管开口处软组织肿块，局部沿支气管生长，FDG代谢增高，肺癌考虑；②右肺门、纵隔4R区高代谢肿大淋巴结，倾向转移；余纵隔及左肺门多发淋巴结伴高代谢，倾向炎性增生，建议随诊；患者偶有咳嗽，胸闷气急，拟MDT。"""

    # 调用函数
    structured_report = structure_medical_report_with_qwen(report_text)

    # 打印结果
    print("\n--- 结构化结果 ---")
    print(json.dumps(structured_report, indent=2, ensure_ascii=False))
