"""Write a small synthetic corpus of Portuguese expense descriptions.

Four kinds of document (energy bills, vehicle maintenance, pest control and
cleaning, internet and software), mixed with sentences that every document
shares, so the clustering has something to get wrong. The true group of each
file goes to labels.csv, which cluster_documents.py can use to score itself.
"""
import csv
import random
from pathlib import Path

TOPICS = {
    "energia": [
        "Conta de energia elétrica referente ao mês de {mes} da unidade {local}.",
        "Consumo de {n} kWh no período, com bandeira tarifária {cor}.",
        "Fatura da distribuidora de energia com demanda contratada de {n} kW.",
        "Energia elétrica da subestação {local}, leitura do medidor em {d}/{m}.",
        "Reajuste da tarifa de energia aplicado a partir de {mes}.",
        "Cobrança de iluminação pública incluída na conta de luz.",
        "Pico de consumo de eletricidade no horário de ponta.",
        "Multa por atraso no pagamento da conta de luz de {mes}.",
    ],
    "veiculos": [
        "Revisão de {km} km da caminhonete placa {placa}.",
        "Troca de óleo, filtros e pastilhas de freio do caminhão de apoio.",
        "Alinhamento, balanceamento e troca de dois pneus da frota.",
        "Conserto da suspensão do veículo placa {placa} em oficina credenciada.",
        "Abastecimento de diesel para os veículos da equipe de campo.",
        "Licenciamento anual e seguro obrigatório da caminhonete.",
        "Lavagem e higienização interna da van de transporte.",
        "Guincho para levar o caminhão até a oficina mecânica.",
    ],
    "pragas_limpeza": [
        "Serviço de dedetização e controle de pragas urbanas na sede {local}.",
        "Aplicação de gel contra baratas e iscas para roedores no almoxarifado.",
        "Limpeza e desinfecção da caixa d'água do escritório regional.",
        "Contratação de empresa de limpeza para conservação do prédio.",
        "Descupinização das estruturas de madeira do depósito.",
        "Compra de produtos de limpeza, detergente e desinfetante.",
        "Faxina pesada após a reforma do refeitório.",
        "Controle de pombos e morcegos no telhado do galpão.",
    ],
    "ti": [
        "Assinatura mensal de internet fibra de {n} Mbps para a base {local}.",
        "Licenças de software de escritório para a equipe administrativa.",
        "Suporte técnico remoto e manutenção dos computadores da unidade.",
        "Compra de roteador e switch para a rede da base operacional.",
        "Serviço de armazenamento em nuvem e backup dos arquivos.",
        "Renovação do antivírus e do firewall da rede corporativa.",
        "Troca do notebook do analista e configuração do e-mail.",
        "Plano de telefonia móvel com pacote de dados para a equipe.",
    ],
}
SHARED = [
    "Pagamento aprovado pelo gestor da área.",
    "Nota fiscal emitida em {d}/{m}/2024.",
    "Valor lançado no centro de custo {cc}.",
    "Documento anexado ao processo de reembolso.",
]
MESES = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto"]
LOCAIS = ["Rio Verde", "Campo Norte", "Serra Azul", "Vila Nova", "Lagoa Seca"]


def fill(template: str, rng: random.Random) -> str:
    return template.format(
        mes=rng.choice(MESES), local=rng.choice(LOCAIS), n=rng.randint(50, 900),
        cor=rng.choice(["verde", "amarela", "vermelha"]), d=rng.randint(1, 28),
        m=rng.randint(1, 12), km=rng.choice([10000, 20000, 40000]), cc=rng.randint(10, 99),
        placa="".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(3)) + f"{rng.randint(0, 9)}A{rng.randint(10, 99)}",
    )


def main(per_topic: int = 12, seed: int = 0) -> None:
    rng = random.Random(seed)
    out = Path(__file__).parent / "docs"
    out.mkdir(exist_ok=True)
    rows = []
    for topic, sentences in TOPICS.items():
        for i in range(per_topic):
            text = [fill(s, rng) for s in rng.sample(sentences, 3)]
            text.append(fill(rng.choice(SHARED), rng))
            rng.shuffle(text)
            name = f"{topic}_{i:02d}.txt"
            (out / name).write_text(" ".join(text) + "\n", encoding="utf-8")
            rows.append((name, topic))
    with open(Path(__file__).parent / "labels.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("file", "topic"), *rows])
    print(f"{len(rows)} documents written to {out}")


if __name__ == "__main__":
    main()
