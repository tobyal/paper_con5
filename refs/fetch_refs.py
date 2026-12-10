import urllib.request, re, html

urls = [
    'https://aclanthology.org/2026.emnlp-main.2508/',
    'https://aclanthology.org/2026.acl-long.2194/',
    'https://aclanthology.org/2025.naacl-long.299/',
    'https://aclanthology.org/2026.emnlp-main.2064/',
    'https://aclanthology.org/2026.emnlp-main.2362/',
    'https://aclanthology.org/2026.emnlp-main.2353/',
    'https://aclanthology.org/2026.emnlp-main.1031/',
    'https://aclanthology.org/2025.naacl-long.233/',
    'https://aclanthology.org/2025.emnlp-main.1657/',
]
out = []
for u in urls:
    try:
        req = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'})
        text = urllib.request.urlopen(req, timeout=20).read().decode('utf-8', 'ignore')
        t = re.search(r'<title>(.*?)</title>', text, re.S)
        a = re.search(r'class="card-body acl-abstract">(.*?)</div>', text, re.S)
        title = html.unescape(re.sub(r'<.*?>', '', t.group(1)).strip()) if t else u
        abst = html.unescape(re.sub(r'<.*?>', ' ', a.group(1)).strip()) if a else 'N/A'
        abst = re.sub(r'\s+', ' ', abst)
        out.append(f'### {title}\nURL: {u}\n{abst}\n')
    except Exception as e:
        out.append(f'### ERR {u}: {e}\n')
s = '\n'.join(out)
with open('/mnt/sda/ubuntu/lkx/papers/paper_con5/refs/abstracts.txt', 'w') as f:
    f.write(s)
print(s)
