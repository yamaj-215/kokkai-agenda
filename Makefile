.PHONY: site daily
site:
	python -m kokkai_agenda.site

# 毎日の更新。手順は docs/operations.md にある。
daily:
	python -m kokkai_agenda.daily
