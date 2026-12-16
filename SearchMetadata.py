_EMPTY = "None"


class SearchMetadata:

    def __init__(self, image_data):
        self._image_data = image_data
        self._prompts = []
        self._cache = {}
        for uuid in image_data.get_uuids():
            text = image_data.get_prompt(uuid)
            if text is not None and text != _EMPTY:
                self._prompts.append((uuid, text))

    def prompt(self, sub: str) -> list:
        cached = self._cache.get(sub)
        if cached is not None:
            return list(cached)
        matches = [uuid for uuid, text in self._prompts if sub in text]
        self._cache[sub] = matches
        return list(matches)

    def _search_field(self, getter, sub: str) -> list:
        result = []
        for uuid in self._image_data.get_uuids():
            value = getter(uuid)
            if value is not None and value != _EMPTY and sub in value:
                result.append(uuid)
        return result

    def model(self, sub: str) -> list:
        return self._search_field(self._image_data.get_model, sub)

    def seed(self, sub: str) -> list:
        return self._search_field(self._image_data.get_seed, sub)

    def cfg_scale(self, sub: str) -> list:
        return self._search_field(self._image_data.get_cfg_scale, sub)

    def steps(self, sub: str) -> list:
        return self._search_field(self._image_data.get_steps, sub)

    def sampler(self, sub: str) -> list:
        return self._search_field(self._image_data.get_sampler, sub)

    def date(self, sub: str) -> list:
        return self._search_field(self._image_data.get_created_date, sub)

    def and_operator(self, list1: list, list2: list) -> list:
        in_second = set(list2)
        seen = set()
        result = []
        for uuid in list1:
            if uuid in in_second and uuid not in seen:
                seen.add(uuid)
                result.append(uuid)
        return result

    def or_operator(self, list1: list, list2: list) -> list:
        seen = set()
        result = []
        for uuid in list1:
            if uuid not in seen:
                seen.add(uuid)
                result.append(uuid)
        for uuid in list2:
            if uuid not in seen:
                seen.add(uuid)
                result.append(uuid)
        return result

    def __len__(self):
        return len(self._prompts)

    def __str__(self):
        return f"SearchMetadata: {len(self._prompts)} prompts indexats"
