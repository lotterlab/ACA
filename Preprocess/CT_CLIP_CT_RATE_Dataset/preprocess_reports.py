import argparse
import json
from collections import defaultdict
from pathlib import Path
import os
import re

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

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

CTRATE_DATASET = Path("/path/to/ctrate/dataset")
REPORTS = {
    'train': str(CTRATE_DATASET / 'radiology_text_reports' / 'train_reports.csv'),
    'val':   str(CTRATE_DATASET / 'radiology_text_reports' / 'validation_reports.csv'),
}

OUTPUT_DIR = CTRATE_DATASET / 'organ_text_fixed'
MODEL_ID   = 'Qwen/Qwen3-4B-Instruct-2507'
BATCH_SIZE = 64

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


def process_scan(findings, impression, tokenizer, model, device):
    findings_descs   = process_section(findings,   ORGAN_NAMES, tokenizer, model, device)
    impression_descs = process_section(impression, ORGAN_NAMES, tokenizer, model, device)

    descriptions = {}
    normality    = {}
    for organ in ORGAN_NAMES:
        f_desc = findings_descs.get(organ)
        i_desc = impression_descs.get(organ)
        if f_desc is None and i_desc is None:
            descriptions[organ] = f'{organ} shows no significant abnormalities.'
            normality[organ]    = True
        else:
            parts = [d for d in (f_desc, i_desc) if d is not None]
            descriptions[organ] = ' '.join(parts).strip()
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


def build_key_to_volumes(splits):
    key_to_volumes: dict[str, list] = defaultdict(list)
    for split in splits:
        df = pd.read_csv(REPORTS[split])
        for _, row in df.iterrows():
            vol_id   = str(row['VolumeName']).replace('.nii.gz', '')
            scan_key = re.sub(r'_\d+$', '', vol_id)
            key_to_volumes[scan_key].append((vol_id, row))
    return key_to_volumes


def worker(rank, chunks, key_to_volumes, batch_size, device):
    global BATCH_SIZE
    BATCH_SIZE = batch_size
    scan_keys  = chunks[rank]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer, model, device = load_model(device)
    print(f'[worker {rank}] ready — {len(scan_keys)} scan keys')

    for scan_key in tqdm(scan_keys, desc=f'worker {rank}', position=rank):
        vol_rows = key_to_volumes[scan_key]
        if all((OUTPUT_DIR / f'{vid}.json').exists() for vid, _ in vol_rows):
            continue

        _, row     = vol_rows[0]
        findings   = str(row.get('Findings_EN',    '') or '')
        impression = str(row.get('Impressions_EN', '') or '')

        descriptions, normality = process_scan(findings, impression,
                                               tokenizer, model, device)
        payload = json.dumps({'descriptions': descriptions, 'normality': normality},
                             indent=2)
        for vid, _ in vol_rows:
            (OUTPUT_DIR / f'{vid}.json').write_text(payload)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split',       default='both', choices=['train', 'val', 'both'])
    parser.add_argument('--batch_size',  type=int, default=BATCH_SIZE)
    parser.add_argument('--device',      default='cuda:2')
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()

    splits         = ['train', 'val'] if args.split == 'both' else [args.split]
    key_to_volumes = build_key_to_volumes(splits)
    all_keys       = list(key_to_volumes.keys())
    print(f'Total unique scan keys: {len(all_keys)}  |  workers: {args.num_workers}')

    chunks = [all_keys[i::args.num_workers] for i in range(args.num_workers)]

    import torch.multiprocessing as mp
    mp.spawn(worker,
             args=(chunks, key_to_volumes, args.batch_size, args.device),
             nprocs=args.num_workers,
             join=True)

    print('\nDone. Outputs in:', OUTPUT_DIR)


if __name__ == '__main__':
    main()
