from .pope_loader import POPEDataSet
import torch
from tqdm import tqdm
from PIL import Image


def print_acc(pred_list, label_list):
    pos = 1
    neg = 0
    yes_ratio = pred_list.count(1) / len(pred_list)
    # unknown_ratio = pred_list.count(2) / len(pred_list)

    TP, TN, FP, FN = 0, 0, 0, 0
    for pred, label in zip(pred_list, label_list):
        if pred == pos and label == pos:
            TP += 1
        elif pred == pos and label == neg:
            FP += 1
        elif pred == neg and label == neg:
            TN += 1
        elif pred == neg and label == pos:
            FN += 1

    precision = float(TP) / float(TP + FP)
    recall = float(TP) / float(TP + FN)
    f1 = 2*precision*recall / (precision + recall)
    acc = (TP + TN) / (TP + TN + FP + FN)

    return acc, precision, recall, f1, yes_ratio

def recorder(out, pred_list):
    NEG_WORDS = ["No", "not", "no", "NO"]
    
    if isinstance(out, str):
        lines = out.split('\n')
    else:
        lines = out
    
    has_neg = False
    
    for line in lines:
        clean_line = line.split(':', 1)[-1].strip()
        clean_line = clean_line.replace('.', '').replace(',', '')
        words = clean_line.lower().split()
        
        if any(word in [w.lower() for w in NEG_WORDS] for word in words) or \
           any(word.endswith("n't") for word in words):
            has_neg = True
            break
    
    pred_list.append(0 if has_neg else 1)
    return pred_list

def pope_eval(model, processor, pope_path, data_path):


    # load pope data
    pope_dataset = POPEDataSet(
        pope_path=pope_path, 
        data_path=data_path
    )
    pope_loader = torch.utils.data.DataLoader(
        pope_dataset, 
        batch_size=1, 
        shuffle=False, 
        num_workers=2,
        persistent_workers=True,
        drop_last=False
    )

    print ("load data finished")
    pred_list, label_list = [], []
    for batch_id, data in tqdm(enumerate(pope_loader), total=len(pope_loader)):
        image_path = data["image_path"]
        image = Image.open(image_path[0]).convert('RGB')
        qu = data["query"]
        label = data["label"]
        label_list.append(int(label.cpu().detach()[0].item()))
        # print("label_list:",label_list)

        inputs = processor(
                        text=f"USER: <image>\n{qu}\nASSISTANT:",
                        images=image,
                        return_tensors="pt"
                    ).to(model.device)
        with torch.inference_mode():
                        outputs = model.generate(
                        **inputs,
                        do_sample=True,
                        temperature=1.0,
                        num_beams=3,
                        max_new_tokens=128,
                        
                        early_stopping=True)
        # print(idx, response)
        response = processor.decode(outputs[0], skip_special_tokens=True)
        response = response.split('ASSISTANT:')[-1]
        # print(response)
        pred_list = recorder(response, pred_list)
        # print("pred_list:",pred_list)
    if len(pred_list) != 0:
            acc, precision, recall, f1, yes_ratio = print_acc(pred_list, label_list)
            print("acc: {}, precision: {}, recall: {}, f1: {}, yes_ratio: {}".format(acc, precision, recall, f1, yes_ratio))
    return acc, precision, recall, f1, yes_ratio
