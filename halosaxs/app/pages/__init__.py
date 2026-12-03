"""The pages of the main window, in rail order (halosaxs.app.main.PERSPECTIVES names them)."""
from halosaxs.app.pages.base import Page
from halosaxs.app.pages.curves import CurvesPage
from halosaxs.app.pages.export import ExportPage
from halosaxs.app.pages.models import ModelsPage
from halosaxs.app.pages.project import ProjectPage
from halosaxs.app.pages.robustness import RobustnessPage

PAGES = {"project": ProjectPage, "curves": CurvesPage, "models": ModelsPage, "robustness": RobustnessPage,
         "export": ExportPage}

__all__ = ["PAGES", "Page", "ProjectPage", "CurvesPage", "ModelsPage", "RobustnessPage", "ExportPage"]
