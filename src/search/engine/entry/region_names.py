"""Names of the world's regions in the languages people search in (`REGIONS`).

resolvekit's geo modules store most regions in English only. Each line of `_REGION_TABLE` is a region:
its English name as the parser should read it and its other English names, then its names in
German, Spanish, French, Portuguese and Swahili, then the forms that only point to it: the
adjectives, the people and the German genitive. The names start from Unicode CLDR's territory
list, with the other everyday ones added.

Names that can mean a country are left out: "África do Sul", "Afrika Kusini" and "Afrika ya
Kusini" are South Africa, and "America" and "Amerika" often the United States. Groups with a
membership, such as the European Union, are left out too.
"""

from __future__ import annotations

from dataclasses import dataclass

_REGION_TABLE = """
Africa | Afrika, África, Afrique | African, Africans, Afrikas, afrikanische, afrikanischen, afrikanischer, afrikanisches, africano, africana, africanos, africanas, africain, africaine, africains, africaines
West Africa: Western Africa | Westafrika, África occidental, África del Oeste, oeste de África, Afrique occidentale, Afrique de l'Ouest, ouest de l'Afrique, África Ocidental, África do Oeste, oeste da África, Afrika Magharibi, Afrika ya Magharibi, Magharibi mwa Afrika | West African, Western African, Westafrikanische, Westafrikanischen, Westafrikanischer, Westafrikanisches, Westafrikas
East Africa: Eastern Africa | Ostafrika, África oriental, África del Este, este de África, Afrique orientale, Afrique de l'Est, est de l'Afrique, África Oriental, África do Leste, leste da África, Afrika Mashariki, Afrika ya Mashariki, Mashariki mwa Afrika | East African, Eastern African, Ostafrikanische, Ostafrikanischen, Ostafrikanischer, Ostafrikanisches, Ostafrikas
North Africa: Northern Africa | Nordafrika, África septentrional, África del Norte, norte de África, Afrique septentrionale, Afrique du Nord, nord de l'Afrique, África Setentrional, África do Norte, norte da África, Afrika Kaskazini, Afrika ya Kaskazini, Kaskazini mwa Afrika | North African, Northern African, Nordafrikanische, Nordafrikanischen, Nordafrikanischer, Nordafrikanisches, Nordafrikas
Central Africa: Middle Africa | Zentralafrika, África central, centro de África, Afrique centrale, centre de l'Afrique, África Central, centro da África, Afrika Kati, Afrika ya Kati, Kati mwa Afrika | Central African, Zentralafrikanische, Zentralafrikanischen, Zentralafrikanischer, Zentralafrikanisches, Zentralafrikas
Southern Africa | Südliches Afrika, südlichen Afrika, África meridional, África austral, sur de África, Afrique australe, Afrique méridionale, sud de l'Afrique, sul da África, Kusini mwa Afrika | Southern African
Sub-Saharan Africa: Subsaharan Africa, SSA | Subsahara-Afrika, Sub-Sahara-Afrika, Afrika südlich der Sahara, África subsahariana, África Sub-sahariana, Afrique subsaharienne, Afrique sub-saharienne, África Subsaariana, Afrika ya Kusini mwa Jangwa la Sahara, Afrika Kusini mwa Jangwa la Sahara, Kusini mwa Jangwa la Sahara | Sub-Saharan, Subsaharan, Sub-Saharan African, subsaharische, subsaharischen, subsaharischer, subsaharisches, subsahariano, subsahariana, subsaharianos, subsaharianas, subsaharien, subsaharienne, subsahariens, subsahariennes, subsaariano, subsaariana, subsaarianos, subsaarianas
Asia | Asien, Asie, Ásia | Asian, Asians, Asiens, asiatische, asiatischen, asiatischer, asiatisches, asiático, asiática, asiáticos, asiáticas, asiatique, asiatiques
East Asia: Eastern Asia | Ostasien, Asia oriental, Asia del Este, este de Asia, Asie orientale, Asie de l'Est, est de l'Asie, Ásia Oriental, Ásia do Leste, leste da Ásia, Asia Mashariki, Asia ya Mashariki, Mashariki mwa Asia | East Asian, Eastern Asian, Ostasiatische, Ostasiatischen, Ostasiatischer, Ostasiatisches, Ostasiens
South Asia: Southern Asia | Südasien, Asia meridional, Asia del Sur, sur de Asia, Asie méridionale, Asie du Sud, sud de l'Asie, Ásia Meridional, Ásia do Sul, sul da Ásia, Asia Kusini, Asia ya Kusini, Kusini mwa Asia | South Asian, Southern Asian, Südasiatische, Südasiatischen, Südasiatischer, Südasiatisches, Südasiens
Southeast Asia: South-East Asia, South-eastern Asia | Südostasien, Sudeste asiático, Sureste asiático, sudeste de Asia, sureste de Asia, Asie du Sud-Est, sud-est de l'Asie, sudeste da Ásia, Asia Kusini Mashariki, Asia ya Kusini Mashariki, Kusini Mashariki mwa Asia | Southeast Asian, South-East Asian, Südostasiens, südostasiatische, südostasiatischen, südostasiatischer, südostasiatisches
Central Asia | Zentralasien, Asia central, centro de Asia, Asie centrale, centre de l'Asie, Ásia Central, centro da Ásia, Asia Kati, Asia ya Kati, Kati mwa Asia | Central Asian, Zentralasiatische, Zentralasiatischen, Zentralasiatischer, Zentralasiatisches, Zentralasiens
Western Asia: West Asia | Westasien, Asia occidental, Asia del Oeste, oeste de Asia, Asie occidentale, Asie de l'Ouest, ouest de l'Asie, Ásia Ocidental, Ásia do Oeste, oeste da Ásia, Asia Magharibi, Asia ya Magharibi, Magharibi mwa Asia | West Asian, Western Asian, Westasiatische, Westasiatischen, Westasiatischer, Westasiatisches, Westasiens
Middle East: Mideast | Naher Osten, Nahen Osten, Nahost, Oriente Medio, Oriente Próximo, Moyen-Orient, Proche-Orient, Oriente Médio, Médio Oriente, Mashariki ya Kati | Middle Eastern
Europe | Europa, Ulaya | European, Europeans, Europas, europäische, europäischen, europäischer, europäisches, europeo, europea, europeos, europeas, européen, européenne, européens, européennes, europeu, europeia, europeus, europeias
Western Europe: West Europe | Westeuropa, Europa occidental, Europa del Oeste, oeste de Europa, Europe occidentale, Europe de l'Ouest, ouest de l'Europe, Europa Ocidental, Europa do Oeste, oeste da Europa, Ulaya Magharibi, Ulaya ya Magharibi, Magharibi mwa Ulaya | West European, Western European, Westeuropäische, Westeuropäischen, Westeuropäischer, Westeuropäisches, Westeuropas
Eastern Europe: East Europe | Osteuropa, Europa oriental, Europa del Este, este de Europa, Europe orientale, Europe de l'Est, est de l'Europe, Europa Oriental, Europa do Leste, leste da Europa, Ulaya Mashariki, Ulaya ya Mashariki, Mashariki mwa Ulaya | East European, Eastern European, Osteuropäische, Osteuropäischen, Osteuropäischer, Osteuropäisches, Osteuropas
Northern Europe: North Europe | Nordeuropa, Europa septentrional, Europa del Norte, norte de Europa, Europe septentrionale, Europe du Nord, nord de l'Europe, Europa Setentrional, Europa do Norte, norte da Europa, Ulaya Kaskazini, Ulaya ya Kaskazini, Kaskazini mwa Ulaya | North European, Northern European, Nordeuropäische, Nordeuropäischen, Nordeuropäischer, Nordeuropäisches, Nordeuropas
Southern Europe: South Europe | Südeuropa, Europa meridional, Europa del Sur, sur de Europa, Europe méridionale, Europe du Sud, sud de l'Europe, Europa Meridional, Europa do Sul, sul da Europa, Ulaya Kusini, Ulaya ya Kusini, Kusini mwa Ulaya | South European, Southern European, Südeuropäische, Südeuropäischen, Südeuropäischer, Südeuropäisches, Südeuropas
North America: Northern America | Nordamerika, Nördliches Amerika, Norteamérica, América del Norte, Amérique du Nord, Amérique septentrionale, América do Norte, América Setentrional, Amerika Kaskazini, Amerika ya Kaskazini | North American, Nordamerikas
Central America | Mittelamerika, Zentralamerika, Centroamérica, América Central, Amérique centrale, Amerika ya Kati, Amerika Kati | Central American, Mittelamerikas, Zentralamerikas, centroamericano, centroamericana, centroamericanos, centroamericanas
South America | Südamerika, Sudamérica, Suramérica, América del Sur, Amérique du Sud, América do Sul, Amerika Kusini, Amerika ya Kusini | South American, Südamerikas, südamerikanische, südamerikanischen, südamerikanischer, südamerikanisches, sudamericano, sudamericana, sudamericanos, sudamericanas, sud-américain, sud-américaine, sud-américains, sud-américaines, sul-americano, sul-americana, sul-americanos, sul-americanas
Latin America: LAC, LATAM | Lateinamerika, Latinoamérica, América Latina, Amérique latine, Amerika ya Kilatini, Amerika Kilatini | Latin American, Latin Americans, Lateinamerikas, lateinamerikanische, lateinamerikanischen, lateinamerikanischer, lateinamerikanisches, latinoamericano, latinoamericana, latinoamericanos, latinoamericanas, latino-américain, latino-américaine, latino-américains, latino-américaines, latino-americano, latino-americana, latino-americanos, latino-americanas
Caribbean: the Caribbean | Karibik, Caribe, Caraïbes, Antilles, Karibi, Karibiani, Karibea | caribeño, caribeña, caribeños, caribeñas, caribenho, caribenha, caribenhos, caribenhas, karibische, karibischen, karibischer
Oceania | Ozeanien, Oceanía, Océanie
Melanesia | Melanesien, Mélanésie, Melanésia
Polynesia | Polynesien, Polinesia, Polynésie, Polinésia
"""


@dataclass(frozen=True, slots=True)
class Region:
    """A region's English name as the parser should read it, its other English names, its names
    in the other languages, and the adjective, people and genitive forms in any language."""

    name: str
    english: tuple[str, ...]
    other: tuple[str, ...]
    forms: tuple[str, ...]


def _split(names: str) -> tuple[str, ...]:
    return tuple(name for part in names.split(",") if (name := part.strip()))


def _regions() -> tuple[Region, ...]:
    out = []
    for line in _REGION_TABLE.strip().splitlines():
        in_english, other, forms = f"{line}||".split("|")[:3]
        name, _, english = in_english.partition(":")
        out.append(Region(name.strip(), _split(english), _split(other), _split(forms)))
    return tuple(out)


REGIONS = _regions()
