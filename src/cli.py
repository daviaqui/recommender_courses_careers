import click
import pandas as pd
from .recommender import CoursesCareersRecommender

@click.group()
def cli():
    """CLI do Recomendador de Cursos e Carreiras."""

@cli.command("recommend")
@click.option("--user", "-u", required=True, help="ID do usuário (ex.: U001)")
@click.option("--goal", "-g", required=True, help="Objetivo (ex.: 'analise de dados')")
@click.option("--skills", "-s", default="", help="Skills atuais separadas por vírgula")
@click.option("--level", "-l", default="Beginner", help="Nível: Beginner/Intermediate/Advanced")
@click.option("--topk", "-k", default=5, help="Quantidade de recomendações")
def recommend_cmd(user, goal, skills, level, topk):
    rec = CoursesCareersRecommender(topk=topk)
    courses = rec.recommend_courses(user, goal, skills, level)
    careers = rec.recommend_careers(goal, skills, topk=3)
    gaps = rec.skill_gaps(courses['course_id'].tolist())

    click.echo("\n===== Cursos Recomendados =====")
    for i, row in courses.reset_index(drop=True).iterrows():
        click.echo(f"{i+1}. {row['title']} ({row['provider']}) - nível {row['level']} | score={row['score']:.3f}")
    click.echo("\n===== Carreiras Relacionadas =====")
    for i, row in careers.reset_index(drop=True).iterrows():
        click.echo(f"{i+1}. {row['name']} ({row['seniority']}) | skills-chave: {row['core_skills']}")
    click.echo("\n===== Gaps de Habilidades (sugestão de foco) =====")
    if gaps:
        click.echo(", ".join(gaps))
    else:
        click.echo("Nenhum gap identificado com base no top de carreiras.")

if __name__ == "__main__":
    cli()
