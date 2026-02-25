import urllib.request
import json

def query_model(prompt, model="phi3", url="http://localhost:11434/api/chat"):
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],  # 注意是 messages 不是 message
        "stream": False,  # 关闭流式响应
        "options": {
            "seed": 123,
            "temperature": 0,
            "num_ctx": 2048
        }
    }
    
    payload = json.dumps(data).encode("utf-8")
    request = urllib.request.Request(url, data=payload, method="POST")
    request.add_header("Content-Type", "application/json")
    
    try:
        with urllib.request.urlopen(request) as response:
            full_response = response.read().decode("utf-8")
            response_json = json.loads(full_response)
            
            # 尝试不同可能的响应结构
            if "message" in response_json and "content" in response_json["message"]:
                return response_json["message"]["content"]
            elif "response" in response_json:
                return response_json["response"]
            else:
                print("未知响应结构:", response_json)
                return str(response_json)
                
    except Exception as e:
        print(f"请求出错: {e}")
        return None

# # 测试
# result = query_model("what do Llamas eat?")
# print(result)
from download_data import format_input
from pathlib import Path
file_path=Path(r"C:\Users\31466\Desktop\GPT-model\finetuning_2\instruction-data-with-response.json")
with open(file_path, 'r', encoding='utf-8') as f:
    test_data = json.load(f)
# for entry in test_data[:3]:
#     prompt = (
#         f"Given the input `{format_input(entry)}` "
#         f"and correct output `{entry['output']}`, "
#         f"score the model response `{entry['model_response']}`"
#         f" on a scale from 0 to 100, where 100 is the best score. "
#     )
#     print("\nDataset response:")
#     print(">>", entry['output'])
#     print("\nModel response:")
#     print(">>", entry["model_response"])
#     print("\nScore:")
#     print(">>", query_model(prompt))
#     print("\n-------------------------")
from tqdm import tqdm
def generate_model_scores(json_data, json_key, model="phi3"):
    scores = []
    for entry in tqdm(json_data, desc="Scoring entries"):
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            f" on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only."
        )
        score = query_model(prompt, model)
        try:
            scores.append(int(score))
        except ValueError:
            print(f"Could not convert score: {score}")
            continue

    return scores


scores = generate_model_scores(test_data, "model_response")
print(f"Number of scores: {len(scores)} of {len(test_data)}")
print(f"Average score: {sum(scores)/len(scores):.2f}\n")