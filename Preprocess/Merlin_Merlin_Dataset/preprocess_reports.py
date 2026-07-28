import argparse
import json
from pathlib import Path
import os
import re

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MERLIN_DATASET = Path("/path/to/merlin/dataset")
REPORTS_XLSX   = MERLIN_DATASET / 'reports_final.xlsx'
OUTPUT_DIR     = MERLIN_DATASET / 'merlin_organ_text'
MODEL_ID       = 'Qwen/Qwen3-4B-Instruct-2507'
BATCH_SIZE     = 64

ORGAN_NAMES = [
    'spleen', 'kidney', 'gallbladder', 'liver', 'stomach', 'pancreas',
    'adrenal_gland', 'lung', 'esophagus', 'trachea', 'thyroid_gland',
    'small_bowel', 'colon', 'urinary_bladder', 'prostate', 'sacrum',
    'lumbar_vertebrae', 'thoracic_vertebrae', 'cervical_vertebrae', 'heart',
    'aorta', 'pulmonary_vein', 'brachiocephalic_trunk', 'subclavian_artery',
    'common_carotid_artery', 'brachiocephalic_vein', 'vena_cava',
    'portal_vein_and_splenic_vein', 'iliac_artery', 'iliac_vena', 'humerus',
    'scapula', 'clavicula', 'femur', 'hip', 'spinal_cord', 'gluteus',
    'autochthon', 'iliopsoas', 'brain', 'skull', 'rib', 'sternum',
    'costal_cartilages',
]

SUBSTRUCTURE_MAP: dict[str, list[str]] = {
    'spleen':                       ['splenic'],
    'kidney':                       ['renal', 'nephro', 'nephr', 'kidney cyst',
                                     'renal cyst', 'glomerul'],
    'gallbladder':                  ['cholelith', 'cholecyst', 'biliary', 'choledoch'],
    'liver':                        ['hepatic', 'hepato', 'hepat'],
    'stomach':                      ['gastric', 'gastro', 'gastr'],
    'pancreas':                     ['pancreatic'],
    'adrenal_gland':                ['adrenal cortex', 'adrenal medulla',
                                     'suprarenal', 'adrenocort'],
    'lung':                         ['upper lobe', 'lower lobe', 'middle lobe',
                                     'pulmonary', 'bronch', 'alveol', 'lobar', 'lobe'],
    'esophagus':                    ['oesophag', 'gastroesoph', 'esophageal'],
    'trachea':                      ['tracheal', 'tracheobronch'],
    'thyroid_gland':                ['thyroid', 'thyroidal', 'thyromegaly'],
    'small_bowel':                  ['duodenum', 'duodenal', 'jejunum', 'jejunal',
                                     'ileum', 'ileal', 'small intestine'],
    'colon':                        ['cecum', 'caecum', 'ascending colon',
                                     'descending colon', 'sigmoid colon', 'sigmoid',
                                     'rectum', 'rectal', 'large bowel',
                                     'large intestine', 'colonic'],
    'urinary_bladder':              ['bladder', 'vesical', 'cystitis'],
    'prostate':                     ['prostatic', 'prostatism'],
    'sacrum':                       ['sacral', 'S1', 'sacroiliac'],
    'lumbar_vertebrae':             ['lumbar spine', 'lumbar vertebra',
                                     'L1', 'L2', 'L3', 'L4', 'L5', 'lumbosacral'],
    'thoracic_vertebrae':           ['thoracic spine', 'thoracic vertebra',
                                     'T1', 'T2', 'T3', 'T4', 'T5', 'T6',
                                     'T7', 'T8', 'T9', 'T10', 'T11', 'T12'],
    'cervical_vertebrae':           ['cervical spine', 'cervical vertebra',
                                     'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7'],
    'heart':                        ['cardiac', 'myocardium', 'myocardial',
                                     'ventricle', 'ventricular', 'atrium', 'atrial',
                                     'pericardium', 'pericardial', 'mitral',
                                     'tricuspid', 'aortic valve', 'coronary'],
    'aorta':                        ['aortic', 'thoracic aorta', 'abdominal aorta',
                                     'aortic arch', 'aortic root', 'aortic aneurysm'],
    'pulmonary_vein':               ['pulmonary vein', 'pulmonary venous'],
    'brachiocephalic_trunk':        ['innominate artery', 'brachiocephalic artery'],
    'subclavian_artery':            ['subclavian'],
    'common_carotid_artery':        ['carotid artery', 'carotid', 'carotid stenosis'],
    'brachiocephalic_vein':         ['innominate vein', 'brachiocephalic venous'],
    'vena_cava':                    ['superior vena cava', 'inferior vena cava',
                                     'SVC', 'IVC', 'caval'],
    'portal_vein_and_splenic_vein': ['portal vein', 'splenic vein', 'portosplenic',
                                     'portal hypertension', 'portal venous'],
    'iliac_artery':                 ['common iliac artery', 'internal iliac artery',
                                     'external iliac artery', 'iliac arteries'],
    'iliac_vena':                   ['iliac vein', 'iliac veins',
                                     'common iliac vein', 'iliac venous'],
    'humerus':                      ['humeral', 'proximal humerus',
                                     'humeral head', 'humeral shaft'],
    'scapula':                      ['scapular', 'shoulder blade', 'glenoid'],
    'clavicula':                    ['clavicle', 'clavicular', 'collarbone',
                                     'acromioclavicular'],
    'femur':                        ['femoral', 'femoral head', 'femoral neck',
                                     'femoral shaft', 'proximal femur'],
    'hip':                          ['acetabulum', 'acetabular', 'hip joint',
                                     'hip replacement', 'total hip'],
    'spinal_cord':                  ['myelopathy', 'cord compression',
                                     'spinal canal', 'cord signal'],
    'gluteus':                      ['gluteal', 'gluteus maximus',
                                     'gluteus medius', 'gluteus minimus', 'buttock'],
    'autochthon':                   ['paraspinal', 'erector spinae',
                                     'paraspinal muscle', 'back muscle'],
    'iliopsoas':                    ['psoas', 'iliacus', 'psoas muscle',
                                     'hip flexor', 'iliopsoas muscle'],
    'brain':                        ['cerebral', 'intracranial', 'cerebrum',
                                     'cerebellum', 'brainstem', 'cortical'],
    'skull':                        ['cranium', 'cranial', 'calvaria', 'calvarian',
                                     'occipital', 'temporal bone', 'frontal bone'],
    'rib':                          ['costal', 'rib fracture', 'costochondral',
                                     'intercostal'],
    'sternum':                      ['sternal', 'manubrium', 'xiphoid', 'sternotomy'],
    'costal_cartilages':            ['costochondral', 'costal cartilage',
                                     'chondral calcif'],
}

_SUBSTRUCTURE_LOOKUP: dict[str, list[str]] = {
    k.replace('_', ' '): v for k, v in SUBSTRUCTURE_MAP.items()
}


def organ_aliases(organ):
    aliases = _SUBSTRUCTURE_LOOKUP.get(organ.replace('_', ' '), [])
    return ', '.join(aliases) if aliases else ''


def string_match_mentioned(organ, section):
    organ_norm = organ.replace('_', ' ').lower()
    section_l  = section.lower()
    if organ_norm in section_l:
        return True
    return any(term.lower() in section_l
               for term in _SUBSTRUCTURE_LOOKUP.get(organ_norm, []))


MENTION_PROMPT = """\
{section}

You are a professional radiologist. Please determine if the anatomy ({anatomy}{alias_clause}) \
is mentioned in this CT image report. Please answer directly with "Yes" or "No"."""

EXTRACT_PROMPT = """\
{section}

You are a professional radiologist. Please extract the descriptive information \
about the specific anatomy ({anatomy}{alias_clause}) from this CT image diagnostic report. \
Please follow these guidelines:

Precise extraction: Extract the descriptive information directly related to \
{anatomy} from the report.
Specify anatomical details: If the report mentions specific areas, parts, or \
anatomical details of {anatomy}, make sure to include this information in the \
description. This could include affected areas, normal structures, or any \
notable features.
Concise and clear: Directly extract the report content, avoiding unnecessary \
explanations or background.
Format requirement: Please provide the information in the format \
"{anatomy}: descriptive information", ensuring to use {anatomy} as the unified \
prefix for the item. Even if the anatomy has multiple independent parts or \
multiple lateral characteristics, it should be treated and described as a whole, \
returning only one comprehensive piece of information about that anatomy."""

ABNORMALITY_PROMPT = """\
{description}

You are a professional radiologist. Based only on the description above, is the \
{anatomy} abnormal? Answer directly with "Yes" (abnormal finding present) or \
"No" (normal or incidental only)."""


def load_model(device='auto'):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype='auto',
                                                 device_map=device)
    model.eval()
    actual_device = next(model.parameters()).device
    return tokenizer, model, actual_device


def batch_generate(prompts, tokenizer, model, device, max_new_tokens):
    texts = [
        tokenizer.apply_chat_template([{'role': 'user', 'content': p}],
                                      tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    inputs = tokenizer(texts, return_tensors='pt', padding=True).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tokenizer.pad_token_id)
    results = []
    for i, ids in enumerate(out):
        new_ids = ids[len(inputs.input_ids[i]):]
        results.append(tokenizer.decode(new_ids, skip_special_tokens=True).strip())
    return results


def run_in_batches(prompts, tokenizer, model, device, max_new_tokens):
    outputs = []
    for i in range(0, len(prompts), BATCH_SIZE):
        outputs.extend(batch_generate(prompts[i:i + BATCH_SIZE], tokenizer, model,
                                      device, max_new_tokens))
    return outputs


def process_section(section, organs, tokenizer, model, device):
    if not section.strip():
        return {}
    string_yes = [o for o in organs if     string_match_mentioned(o, section)]
    string_no  = [o for o in organs if not string_match_mentioned(o, section)]

    llm_mentioned = []
    if string_no:
        detect_prompts = [
            MENTION_PROMPT.format(section=section, anatomy=o,
                alias_clause=f', also known as {organ_aliases(o)}' if organ_aliases(o) else '')
            for o in string_no
        ]
        detect_responses = run_in_batches(detect_prompts, tokenizer, model, device,
                                          max_new_tokens=5)
        llm_mentioned = [o for o, r in zip(string_no, detect_responses)
                         if r.strip().lower().startswith('yes')]

    mentioned = string_yes + llm_mentioned
    if not mentioned:
        return {}

    extract_prompts = [
        EXTRACT_PROMPT.format(section=section, anatomy=o,
            alias_clause=f', also known as {organ_aliases(o)}' if organ_aliases(o) else '')
        for o in mentioned
    ]
    extract_responses = run_in_batches(extract_prompts, tokenizer, model, device,
                                       max_new_tokens=512)
    return {organ: resp for organ, resp in zip(mentioned, extract_responses)}


def process_scan(findings, tokenizer, model, device):
    findings_descs = process_section(findings, ORGAN_NAMES, tokenizer, model, device)

    descriptions = {}
    normality    = {}
    for organ in ORGAN_NAMES:
        f_desc = findings_descs.get(organ)
        if f_desc is None:
            descriptions[organ] = f'{organ} shows no significant abnormalities.'
            normality[organ]    = True
        else:
            descriptions[organ] = f_desc
            normality[organ]    = False

    mentioned_organs = [o for o in ORGAN_NAMES if not normality[o]]
    if mentioned_organs:
        abn_prompts = [
            ABNORMALITY_PROMPT.format(description=descriptions[o], anatomy=o)
            for o in mentioned_organs
        ]
        abn_responses = run_in_batches(abn_prompts, tokenizer, model, device,
                                       max_new_tokens=5)
        for organ, resp in zip(mentioned_organs, abn_responses):
            normality[organ] = not resp.strip().lower().startswith('yes')

    return descriptions, normality


def main():
    global BATCH_SIZE
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank',       type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--gpu',        type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--case_list',  type=str, default=None)
    args = parser.parse_args()

    BATCH_SIZE = args.batch_size

    df = pd.read_excel(REPORTS_XLSX)
    all_rows = [(str(row['study id']), row.get('Findings', ''))
                for _, row in df.iterrows()]
    all_rows = [(sid, f) for sid, f in all_rows if sid and sid != 'nan']

    if args.case_list:
        with open(args.case_list) as f:
            case_ids = {line.strip() for line in f if line.strip()}
        all_rows = [(sid, f) for sid, f in all_rows if sid in case_ids]

    my_rows = all_rows[args.rank::args.world_size]
    print(f'Rank {args.rank}/{args.world_size} | GPU {args.gpu} | '
          f'{len(my_rows)}/{len(all_rows)} scans assigned')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = f'cuda:{args.gpu}'
    tokenizer, model, actual_device = load_model(device)

    for study_id, findings in tqdm(my_rows, desc=f'rank {args.rank}'):
        out_path = OUTPUT_DIR / f'{study_id}.json'
        if out_path.exists():
            continue
        findings_str = str(findings) if pd.notna(findings) else ''
        descriptions, normality = process_scan(findings_str, tokenizer, model,
                                               actual_device)
        out_path.write_text(json.dumps({'descriptions': descriptions,
                                        'normality': normality}, indent=2))

    print(f'\nRank {args.rank} done. Outputs in: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
