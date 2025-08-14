import json
import dashscope
from dashscope import Generation

class TNMStagingModule:
    def __init__(self, api_key):
        """
        初始化TNM分期模块
        :param api_key: 阿里云DashScope API密钥
        """
        self.api_key = api_key
        dashscope.api_key = api_key
        
        # TNM分期标准
        self.tnm_standards = """
### TNM 分期标准（肺癌）：

#### T 分期（原发肿瘤）：
- TX: 未发现原发肿瘤，或者通过痰细胞学或支气管灌洗发现癌细胞，但影像学及支气管镜无法发现。
- T0: 无原发肿瘤的证据。
- Tis: 原位癌。
- T1: 肿瘤最大径 ≤ 3 cm，周围包绕肺组织及脏层胸膜，支气管镜见肿瘤侵及叶支气管，未侵及主支气管。
  - T1a: 肿瘤最大径 ≤ 1 cm。
  - T1b: 肿瘤最大径 > 1 cm，≤ 2 cm。
  - T1c: 肿瘤最大径 > 2 cm，≤ 3 cm。
- T2: 肿瘤最大径 > 3 cm，≤ 5 cm；侵犯主支气管（不常见的表浅扩散型肿瘤，不论体积大小，侵犯限于支气管管壁时，虽可能侵犯主支气管，仍为 T1），但未侵及隆突；侵及脏层胸膜；有阻塞性肺炎或者部分或全肺肺不张。符合以上任何一个条件即归为 T2。
  - T2a: 肿瘤最大径 > 3 cm，≤ 4 cm。
  - T2b: 肿瘤最大径 > 4 cm，≤ 5 cm。
- T3: 肿瘤最大径 > 5 cm，≤ 7 cm。直接侵犯以下任何一个器官，包括：胸壁（包含肺上沟瘤）、膈神经、心包；同一肺叶出现孤立性癌结节。符合以上任何一个条件即归为 T3。
- T4: 肿瘤最大径 > 7 cm；无论大小，侵及以下任何一个器官，包括：纵隔、心脏、大血管、隆突、喉返神经、主气管、食管、椎体、膈肌；同侧不同肺叶内孤立癌结节。

#### N 分期（区域淋巴结）：
- NX: 区域淋巴结无法评估。
- N0: 无区域淋巴结转移。
- N1: 同侧支气管周围及(或)同侧肺门淋巴结以及肺内淋巴结有转移，包括直接侵犯而累及的。
- N2: 同侧纵隔内及(或)隆突下淋巴结转移。
- N3: 对侧纵隔、对侧肺门、同侧或对侧前斜角肌及锁骨上淋巴结转移。

#### M 分期（远处转移）：
- MX: 远处转移不能被判定。
- M0: 没有远处转移。
- M1: 远处转移。
  - M1a: 局限于胸腔内，包括胸膜播散（恶性胸腔积液、心包积液或胸膜结节）以及对侧肺叶出现癌结节（许多肺癌胸腔积液是由肿瘤引起的，少数患者胸液多次细胞学检查阴性，既不是血性也不是渗液，如果各种因素和临床判断认为渗液和肿瘤无关，那么不应该把胸腔积液纳入分期因素）。
  - M1b: 远处器官单发转移灶为 M1b。
  - M1c: 多个或单个器官多处转移为 M1c。

#### 临床分期标准（TNM组合对应关系）：
- 0期：Tis N0 M0
- I期：
  - IA1期：T1a N0 M0
  - IA2期：T1b N0 M0
  - IA3期：T1c N0 M0
  - IB期：T2a N0 M0
- II期：
  - IIA期：T2b N0 M0
  - IIB期：T1c N1 M0 或 T2a N1 M0 或 T2b N1 M0 或 T3 N0 M0
- III期：
  - IIIA期：T1a-2b N2 M0 或 T3 N1-2 M0 或 T4 N0-1 M0
  - IIIB期：T1-3 N3 M0 或 T4 N2-3 M0
  - IIIC期：T4 N3 M0
- IV期：
  - IVA期：任何T 任何N M1a 或 任何T 任何N M1b
  - IVB期：任何T 任何N M1c
"""

    def build_prompt(self, medical_record):
        """
        构建完整的Prompt
        :param medical_record: 病历报告文本
        :return: 完整的Prompt
        """
        prompt = f"""
你是一名资深的肿瘤科医生，具有丰富的肺癌TNM分期经验。请以专业医生的角度，严格按照TNM分期标准进行精确分析。

**重要提醒：作为专业医生，你必须准确区分以下概念，避免低级错误：**
- **N2（同侧纵隔淋巴结转移）≠ 远处转移**：N2是指同侧纵隔内及/或隆突下淋巴结转移，这属于区域淋巴结转移，不是远处转移
- **N3（对侧纵隔淋巴结转移）≠ 远处转移**：N3是指对侧纵隔、对侧肺门、同侧或对侧前斜角肌及锁骨上淋巴结转移，虽然预后较差，但仍属于区域淋巴结转移范畴
- **M1（远处转移）**：是指肺外器官的转移，如肝、骨、脑、肾上腺等器官转移，或对侧肺叶转移、恶性胸腔积液等

{self.tnm_standards}

### 病历报告：
{medical_record}

### 专业医生分析步骤：
请以资深肿瘤科医生的专业水准，严格按照以下步骤进行分析：

1. **T分期专业判断**：
   - 作为专业医生，仔细分析病历中关于肿瘤大小、位置、侵犯范围的描述
   - 根据TNM标准进行精确的T分期判断

2. **N分期专业判断（重点关注）**：
   - **关键提醒**：纵隔淋巴结转移不等于远处转移！
   - 仔细分析病历中关于淋巴结转移情况的描述
   - 严格区分：同侧肺门(N1) vs 同侧纵隔(N2) vs 对侧纵隔/锁骨上(N3)
   - **纵隔淋巴结转移（无论同侧还是对侧）都属于N分期，不是M分期**
   - 根据标准进行精确的N分期判断

3. **M分期专业判断（避免误判）**：
   - **关键提醒**：只有肺外器官转移才是M1！
   - 仔细分析病历中关于远处转移的描述
   - 严格区分：区域淋巴结转移(N分期) vs 真正的远处器官转移(M分期)
   - **纵隔淋巴结转移不是远处转移，不要误判为M1**
   - 注意区分真正的肿瘤转移与良性病变
   - 根据标准判断M分期

4. **最终分期专业判断**：
   - 根据上面确定的T、N、M分期，严格按照临床分期标准判断最终的临床分期
   - 必须准确匹配TNM组合对应的临床分期
   - 作为专业医生，确保分期的准确性和临床合理性

### 输出要求：
请严格按照以下JSON格式输出结果，不要添加其他内容，确保JSON格式正确：

{{
  "analysis": {{
    "T": "用一句话简要准确的分析T分期的理由",
    "N": "用一句话简要准确的分析N分期的理由", 
    "M": "用一句话简要准确的分析M分期的理由"
  }},
  "TNM": {{
    "Final_Stage": "最终临床分期（必须严格按照TNM组合标准）",
    "T": "T分期，全用大写字母",
    "N": "N分期，全用大写字母",
    "M": "M分期，全用大写字母"
  }},

  analysis 三项必须一针见血、简明扼要，参考：
- T: "T2b - 肿瘤径>4cm且≤5cm"
- N: "N2 - 同侧纵隔/隆突下淋巴结转移"
- M: "M0 - 无远处转移"
TNM 中 T/N/M 必须全大写（如 T2b、N2、M0），Final_Stage 为临床分期（如 "IIIA期"）。
  
}}
"""
        return prompt

    def call_qwen_api(self, prompt):
        """
        调用Qwen-Plus API
        :param prompt: 输入的Prompt
        :return: API返回的结果
        """
        try:
            response = Generation.call(
                model='qwen-plus',  # 使用Qwen-Plus模型
                prompt=prompt,
                temperature=0.1,  # 较低的温度以获得更确定的答案
                max_tokens=2000   # 足够的token数以容纳详细分析
            )
            
            if response.status_code == 200:
                return response.output.text
            else:
                return f"API调用失败: {response.message}"
        except Exception as e:
            return f"API调用异常: {str(e)}"

    def parse_result(self, api_response):
        """
        解析API返回的结果
        :param api_response: API返回的文本
        :return: 解析后的JSON对象
        """
        try:
            # 尝试直接解析JSON
            result = json.loads(api_response)
            return result
        except json.JSONDecodeError:
            # 如果直接解析失败，尝试从文本中提取JSON
            try:
                # 查找第一个{和最后一个}之间的内容
                start = api_response.find('{')
                end = api_response.rfind('}') + 1
                if start != -1 and end > start:
                    json_str = api_response[start:end]
                    result = json.loads(json_str)
                    return result
                else:
                    return {"error": "无法从API响应中提取JSON", "raw_response": api_response}
            except Exception as e:
                return {"error": f"JSON解析失败: {str(e)}", "raw_response": api_response}

    def analyze_tnm_staging(self, medical_record):
        """
        完整的TNM分期分析流程
        :param medical_record: 病历报告文本
        :return: 分析结果
        """
        # 构建Prompt
        prompt = self.build_prompt(medical_record)
        
        # 调用API
        api_response = self.call_qwen_api(prompt)
        
        # 解析结果
        result = self.parse_result(api_response)
        
        return {
            "input_record": medical_record,
            "api_response": api_response,
            "parsed_result": result
        }

def main():
    """
    主函数 - 使用示例
    """
    # TODO: 请在这里填入你的阿里云DashScope API密钥
    API_KEY = "sk-ad4376cd4edb48d5b2dc21ed25bb6842"
    
    # 创建TNM分期模块实例
    tnm_module = TNMStagingModule(API_KEY)
    
    # 获取用户输入的病历报告
    print("=== 肺癌TNM分期分析系统 ===")
    print("请输入病历报告内容（输入'END'结束输入）：")
    
    medical_record_lines = []
    while True:
        line = input()
        if line.strip().upper() == 'END':
            break
        medical_record_lines.append(line)
    
    medical_record = '\n'.join(medical_record_lines)
    
    if not medical_record.strip():
        print("病历报告不能为空！")
        return
    
    print("\n正在分析中，请稍候...")
    
    # 执行分析
    result = tnm_module.analyze_tnm_staging(medical_record)
    
    # 输出结果
    print("\n=== 分析结果 ===")
    if "error" in result["parsed_result"]:
        print(f"分析出错: {result['parsed_result']['error']}")
        print(f"原始响应: {result['parsed_result'].get('raw_response', 'N/A')}")
    else:
        print("详细分析:")
        print(f"T分期分析: {result['parsed_result']['analysis']['T']}")
        print(f"N分期分析: {result['parsed_result']['analysis']['N']}")
        print(f"M分期分析: {result['parsed_result']['analysis']['M']}")
        print(f"\nTNM分期: {result['parsed_result']['TNM']}")
        print(f"完整结果: {result['parsed_result']}")

if __name__ == "__main__":
    main()