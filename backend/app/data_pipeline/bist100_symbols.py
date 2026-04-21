"""
BIST 100 hisse senedi sembol listesi.

yfinance BIST sembollerini '<SEMBOL>.IS' formatında tanır.
Bu modül format dönüşüm yardımcı fonksiyonlarını da sağlar.

Kaynak: BIST resmi BIST 100 endeks bileşenleri (Nisan 2026 itibarıyla).
Endeks bileşenleri periyodik olarak değişebilir; güncellemek için
BIST veri sayfasını kontrol edin: https://www.borsaistanbul.com/
"""

# --- BIST 100 Sembol Listesi (saf BIST formatı, nokta ve .IS olmadan) ---
BIST100_SYMBOLS: list[str] = [
    "ACSEL", "ADEL",  "AEFES", "AFYON", "AGESA", "AGHOL", "AGROT", "AGYO",
    "AHGAZ", "AHSGY", "AKBNK", "AKCNS", "AKFGY", "AKFEN", "AKGRT", "AKMGY",
    "AKSA",  "AKSEN", "AKTAE", "AKYHO", "ALARK", "ALBRK", "ALFAS", "ALGYO",
    "ALKIM", "ALMAD", "ALNTF", "ALTNY", "ANELE", "ANHYT", "ANSGR", "APLOT",
    "ARCLK", "ARDYZ", "ARENA", "ARSAN", "ARTMS", "ASELS", "ASGYO", "ASTOR",
    "ASUZU", "ATAGY", "ATAKP", "ATATP", "ATEKS", "ATLAS", "ATSYH", "AVOD",
    "AVPGY", "AVRSY", "AYDEM", "AYEN",  "AYGAZ", "AZTEK", "BAGFS", "BAKAB",
    "BALAT", "BANVT", "BASCM", "BASGZ", "BERA",  "BFREN", "BIENY", "BIGCH",
    "BIMAS", "BIOEN", "BIONC", "BJKAS", "BLCYT", "BMEKS", "BMSCH", "BNTAS",
    "BORLS", "BORSC", "BOSSA", "BRISA", "BRKO",  "BRKVY", "BRLSM", "BRSAN",
    "BRYAT", "BSOKE", "BTCIM", "BUCIM", "BURCE", "BURVA", "BVSAN", "CCOLA",
    "CELHA", "CEMAS", "CEMTS", "CIMSA", "CLEBI", "CMENT", "CRFSA", "CUSAN",
    # En büyük ve en likit olanlar başa sıralanmış
    "DOAS",  "DOHOL", "ECZYT", "EGEEN", "EKGYO", "ENJSA", "ENKAI", "EREGL",
    "EUPWR", "FENER", "FROTO", "GARAN", "GENIL", "GFGYO", "GLBMD", "GLOB",
    "GLYHO", "GMTAS", "GOODY", "GOZDE", "GRSEL", "GSDHO", "GUBRF", "GUNES",
    "HALKB", "HATEK", "HDFGS", "HLGYO", "HMODA", "HOROZ", "HTTBT", "HUNER",
    "HURGZ", "ICBCT", "ICUGS", "IEYHO", "IHAAS", "IHEVA", "IHGZT", "IHLGM",
    "IHYAY", "IMASM", "INDES", "INFO",  "INTEM", "INVEO", "IPEKE", "ISATR",
    "ISCTR", "ISFIN", "ISGSY", "ISGYO", "ISKUR", "ISYAT", "ITTFK", "IZFAS",
    "IZMDC", "JANTS", "KARTN", "KCHOL", "KENT",  "KERVT", "KLNMA", "KLRHO",
    "KLSER", "KMPUR", "KNFRT", "KONYA", "KOPOL", "KORDS", "KOZAA", "KOZAL",
    "KRDMA", "KRDMB", "KRDMD", "KRONT", "KRPLS", "KRSTL", "KSTUR", "KTLEV",
    "KUTPO", "KZBGY", "LIDER", "LIDFA", "LINK",  "LKMNH", "LOGO",  "LRSHO",
    "LUKSK", "MAGEN", "MAKIM", "MAKRO", "MANAS", "MAVI",  "MEDTR", "MEPET",
    "MERCN", "METEM", "MGROS", "MIATK", "MIGRS", "MIPAZ", "MNDRS", "MNVIV",
    "MOBTL", "MPARK", "MRGYO", "MRKSN", "MSDOS", "MTRKS", "NATEN", "NETAS",
    "NIBAS", "NUHCM", "NTGAZ", "NUGYO", "NUROL", "ODAS",  "OFSYM", "ORCAY",
    "ORGE",  "OSTIM", "OYYAT", "OZGYO", "OZKGY", "PAPIL", "PARSN", "PASEU",
    "PCILT", "PEHOL", "PEGYO", "PEKGY", "PENGD", "PENTA", "PETKM", "PGSUS",
    "PKENT", "PLTUR", "PNLSN", "POLHO", "POLTK", "PRDYM", "PRKAB", "PRKME",
    "PRTAS", "PRZMA", "PSGYO", "PSDTC", "PSILO", "QNBFB", "QNBFL", "RALYH",
    "RAYSG", "REEDR", "REITK", "RYGYO", "SAHOL", "SANEL", "SANFM", "SANKO",
    "SARKY", "SASA",  "SAYAS", "SDTTR", "SEGYO", "SEKFK", "SEKUR", "SELEC",
    "SEYKM", "SILVR", "SISE",  "SKBNK", "SKORJ", "SKYMD", "SMART", "SMRTG",
    "SNKRN", "SODSN", "SOKM",  "SRVGY", "SUMAS", "SUNTK", "SURGY", "SUWEN",
    "TATGD", "TAVHL", "TBORG", "TCELL", "TDGYO", "TEKTU", "TESLA", "THYAO",
    "TKFEN", "TKNSA", "TLMAN", "TMSN",  "TOASO", "TRCAS", "TRGYO", "TRILC",
    "TSKB",  "TTKOM", "TTRAK", "TUKAS", "TUPRS", "TUREX", "TURGG", "TURSG",
    "ULUUN", "ULKER", "UMPAS", "UNIM",  "UNLU",  "UNYEC", "USAK",  "USDTR",
    "VAKBN", "VAKFN", "VAKKO", "VERUS", "VESBE", "VESTL", "VKGYO", "VKING",
    "VRGYO", "YBTAS", "YESIL", "YGYO",  "YKSLN", "YYLGD", "YYAPI", "ZOREN",
    "ZRGYO",
]

# Fazlalar veya tekrarlar olabilir; set'e çevirip tekrar listeye dönüştür
BIST100_SYMBOLS = sorted(set(BIST100_SYMBOLS))


def to_yfinance(symbol: str) -> str:
    """BIST sembolünü yfinance formatına çevirir: 'THYAO' → 'THYAO.IS'"""
    symbol = symbol.strip().upper()
    if not symbol.endswith(".IS"):
        return symbol + ".IS"
    return symbol


def to_bist(yf_symbol: str) -> str:
    """yfinance sembolünü BIST formatına çevirir: 'THYAO.IS' → 'THYAO'"""
    return yf_symbol.strip().upper().replace(".IS", "")


# Yfinance formatındaki sembol listesi (provider'ların direkt kullanacağı)
BIST100_YF: list[str] = [to_yfinance(s) for s in BIST100_SYMBOLS]


if __name__ == "__main__":
    print(f"Toplam sembol sayısı: {len(BIST100_SYMBOLS)}")
    print(f"İlk 10: {BIST100_SYMBOLS[:10]}")
    print(f"yfinance formatı örnek: {BIST100_YF[:3]}")
