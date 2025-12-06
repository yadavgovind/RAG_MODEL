# from sqlalchemy import create_engine, Column, Integer, String
# from sqlalchemy.orm import declarative_base, sessionmaker

# Base = declarative_base()
# engine = create_engine("mysql://agenta:jmhFqbQGWMNlkvnFrbYZ@sourceably-dev.ckibtmj976nm.ap-south-1.rds.amazonaws.com:3306/sourceably-dev")
# SessionLocal = sessionmaker(bind=engine)


from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.orm import declarative_base, sessionmaker
from config import DB_USER
from config import DB_PASS
from config import DB_HOST
from config import DB_PORT
from config import DB_NAME

 
Base = declarative_base()
# engine = create_engine("mysql://{DB_USER}:{DB_PASS}@{DB_HOST}:3306/{DB_NAME}")
# SessionLocal = sessionmaker(bind=engine)
 
SQLALCHEMY_DATABASE_URL = (
    f"mysql+pymysql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

engine = create_engine(SQLALCHEMY_DATABASE_URL, pool_pre_ping=True)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()